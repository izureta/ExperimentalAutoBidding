import numpy as np
import math
import logging
import pandas as pd
# from bidding_train_env.strategy.god_bidding_strategy_bicb import GodBiddingStrategy as PlayerBiddingStrategy
# from bidding_train_env.strategy.player_bicb_bidding_strategy import PlayerBiddingStrategy as PlayerBiddingStrategy
# from bidding_train_env.strategy.god_pid_bidding_strategy_bicb import GodPidBiddingStrategy as PlayerBiddingStrategy
from bidding_train_env.strategy.onlinelp_bidding_strategy_bicb import OnlineLpBiddingStrategy as PlayerBiddingStrategy
# from bidding_train_env.strategy.pid_bidding_strategy_bicb import PidBiddingStrategy as PlayerBiddingStrategy
# from bidding_train_env.strategy.traffic_bidding_strategy_bicb import TrafficPredBiddingStrategy as PlayerBiddingStrategy
from bidding_train_env.dataloader.test_dataloader_bicb import TestDataLoader
from bidding_train_env.environment.offline_env import OfflineEnv

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(name)s] [%(filename)s(%(lineno)d)] [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def getScore_nips(reward, cpv, cpv_upper, cpv_lower):
    beta = 2
    penalty = 1
    if cpv > cpv_upper:
        coef = cpv_upper / (cpv + 1e-10)
        penalty = pow(coef, beta)
    elif cpv < cpv_lower:
        coef = cpv / (cpv_lower + 1e-10)
        penalty = pow(coef, beta)
    return penalty * reward


def run_test():
    """
    offline evaluation
    """

    data_loader = TestDataLoader(file_path='./data/traffic/bicb_test_data_folder/period-13-small.csv')
    env = OfflineEnv()

    keys, test_dict = data_loader.keys, data_loader.test_dict
    advertiserNumberLst = []
    advertiserCategoryIndexLst = []
    budgetLst = []
    RewardLst = []
    CostLst = []
    cpv_realLst = []
    cpm_upper_lst = []
    cpm_lower_lst = []
    scoreLst = []
    goodLst = []
    for key in keys:
        deliveryPeriodIndex, advertiserNumber, advertiserCategoryIndex, budget, cpm_upper, cpm_lower = key
        agent = PlayerBiddingStrategy(budget=budget, category=advertiserCategoryIndex, advertiserId=advertiserNumber,
                                      cpm_upper=cpm_upper, cpm_lower=cpm_lower)
        print(agent.name)
        print("evaluating key {}".format(key))
        num_timeStepIndex, pValues, pValueSigmas, leastWinningCosts = data_loader.mock_data(key)
        advertiserNumberLst.append(advertiserNumber)
        advertiserCategoryIndexLst.append(advertiserCategoryIndex)
        budgetLst.append(budget)
        cpm_upper_lst.append(cpm_upper)
        cpm_lower_lst.append(cpm_lower)
        total_pv = 0

        rewards = np.zeros(num_timeStepIndex)
        history = {
            'historyBids': [],
            'historyAuctionResult': [],
            'historyImpressionResult': [],
            'historyLeastWinningCost': [],
            'historyPValueInfo': []
        }

        for timeStep_index in range(num_timeStepIndex):
            logger.info(f'Timestep Index: {timeStep_index + 1} Begin')

            pValue = pValues[timeStep_index]
            pValueSigma = pValueSigmas[timeStep_index]
            leastWinningCost = leastWinningCosts[timeStep_index]

            if agent.remaining_budget < env.min_remaining_budget:
                bid = np.zeros(pValue.shape[0])
            else:

                bid = agent.bidding(timeStep_index, pValue, pValueSigma, history["historyPValueInfo"],
                                    history["historyBids"],
                                    history["historyAuctionResult"], history["historyImpressionResult"],
                                    history["historyLeastWinningCost"])

            tick_value, tick_cost, tick_status, tick_conversion = env.simulate_ad_bidding(pValue, pValueSigma, bid,
                                                                                          leastWinningCost)

            # Handling over-cost (a timestep costs more than the remaining budget of the bidding advertiser)
            over_cost_ratio = max((np.sum(tick_cost) - agent.remaining_budget) / (np.sum(tick_cost) + 1e-4), 0)
            while over_cost_ratio > 0:
                pv_index = np.where(tick_status == 1)[0]
                N = math.ceil(len(pv_index) * over_cost_ratio)  # 计算 N 的值
                dropped_pv_index = pv_index[-N:]  # 选择 pv_index 中最后 N 个索引
                bid[dropped_pv_index] = 0
                tick_value, tick_cost, tick_status, tick_conversion = env.simulate_ad_bidding(pValue, pValueSigma, bid,
                                                                                              leastWinningCost)
                over_cost_ratio = max((np.sum(tick_cost) - agent.remaining_budget) / (np.sum(tick_cost) + 1e-4), 0)
            agent.remaining_budget -= np.sum(tick_cost)
            rewards[timeStep_index] = np.sum(tick_conversion)
            temHistoryPValueInfo = [(pValue[i], pValueSigma[i]) for i in range(pValue.shape[0])]
            history["historyPValueInfo"].append(np.array(temHistoryPValueInfo))
            history["historyBids"].append(bid)
            history["historyLeastWinningCost"].append(leastWinningCost)
            temAuctionResult = np.array(
                [(tick_status[i], tick_status[i], tick_cost[i]) for i in range(tick_status.shape[0])])
            history["historyAuctionResult"].append(temAuctionResult)
            temImpressionResult = np.array([(tick_value[i], tick_conversion[i]) for i in range(pValue.shape[0])])
            history["historyImpressionResult"].append(temImpressionResult)
            logger.info(f'Timestep Index: {timeStep_index + 1} End')
            total_pv += np.sum(tick_status)
        all_reward = np.sum(rewards)
        all_cost = agent.budget - agent.remaining_budget
        cpv_real = all_cost / (total_pv + 1e-10)
        score = getScore_nips(all_reward, cpv_real, cpm_upper, cpm_lower)

        logger.info(f'Total Reward: {all_reward}')
        logger.info(f'Total Cost: {all_cost}')
        logger.info(f'cpv_real: {cpv_real}')
        logger.info(f'cpv_upper: {cpm_upper}')
        logger.info(f'cpv_lower: {cpm_lower}')
        logger.info(f'Score: {score}')
        RewardLst.append(all_reward)
        CostLst.append(all_cost)
        cpv_realLst.append(cpv_real)
        scoreLst.append(score)
        goodLst.append(1 if (cpm_lower - 1e-4) <= cpv_real <= (cpm_upper + 1e-4) else 0)
    # print(len(advertiserNumberLst), len(advertiserCategoryIndexLst), len(budgetLst), len(cpm_upper_lst), len(cpm_lower_lst), len(RewardLst), len(CostLst), len(cpv_realLst), len(scoreLst), len(goodLst))
    df = pd.DataFrame(
        {
            "advertiserNumber": advertiserNumberLst,
            "advertiserCategoryIndex": advertiserCategoryIndexLst,
            "budget": budgetLst,
            "cpm_upper": cpm_upper_lst,
            "cpm_lower": cpm_lower_lst,
            "Reward": RewardLst,
            "Cost": CostLst,
            "cpv_real": cpv_realLst,
            "score": scoreLst,
            "goodLst": goodLst
        }
    )
    print("Reward_sum: {} Cost_sum: {} score_sum: {} budget_sum: {}".format(sum(RewardLst), sum(CostLst), sum(scoreLst),
                                                                            sum(budgetLst)))
    agent = PlayerBiddingStrategy()
    df.to_csv("./data/{}_test_result.csv".format(agent.name), index=False)


if __name__ == '__main__':
    run_test()
