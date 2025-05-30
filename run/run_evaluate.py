import numpy as np
import math
import logging
import datetime
import pandas as pd
# from bidding_train_env.strategy import PlayerBiddingStrategy
# from bidding_train_env.strategy.onlinelp_bidding_strategy import OnlineLpBiddingStrategy as PlayerBiddingStrategy
# from bidding_train_env.strategy.offlinelp_bidding_strategy import OfflineLpBiddingStrategy as PlayerBiddingStrategy
# from bidding_train_env.strategy.dd_bidding_strategy import DdBiddingStrategy as PlayerBiddingStrategy
from bidding_train_env.strategy.traffic_bidding_strategy import TrafficPredBiddingStrategy as PlayerBiddingStrategy
# from bidding_train_env.strategy.pid_bidding_strategy import PidBiddingStrategy as PlayerBiddingStrategy
# from bidding_train_env.strategy.iql_bidding_strategy import IqlBiddingStrategy as PlayerBiddingStrategy
# from bidding_train_env.strategy.dt_bidding_strategy import DtBiddingStrategy as PlayerBiddingStrategy
# from bidding_train_env.strategy.god_bidding_strategy import GodBiddingStrategy as PlayerBiddingStrategy
from bidding_train_env.dataloader.test_dataloader import TestDataLoader
from bidding_train_env.environment.offline_env import OfflineEnv

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(name)s] [%(filename)s(%(lineno)d)] [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def getScore_nips(reward, cpa, cpa_constraint):
    beta = 2
    penalty = 1
    if cpa > cpa_constraint:
        coef = cpa_constraint / (cpa + 1e-10)
        penalty = pow(coef, beta)
    return penalty * reward


def run_test():
    """
    offline evaluation
    """

    data_loader = TestDataLoader(file_path='./data/traffic/period-13.csv')
    env = OfflineEnv()

    keys, test_dict = data_loader.keys, data_loader.test_dict
    advertiserNumberLst = []
    advertiserCategoryIndexLst = []
    budgetLst = []
    CPAConstraintLst = []
    RewardLst = []
    CostLst = []
    cpa_realLst = []
    cpa_constraintLst = []
    scoreLst = []
    time_cost = []
    for key in keys:
        deliveryPeriodIndex, advertiserNumber, advertiserCategoryIndex, budget, CPAConstraint = key
        agent = PlayerBiddingStrategy(budget=budget, cpa=CPAConstraint, category=advertiserCategoryIndex, advertiserId=advertiserNumber)
        print(agent.name)
        print("evaluating key {}".format(key))
        num_timeStepIndex, pValues, pValueSigmas, leastWinningCosts = data_loader.mock_data(key)
        advertiserNumberLst.append(advertiserNumber)
        advertiserCategoryIndexLst.append(advertiserCategoryIndex)
        budgetLst.append(budget)
        CPAConstraintLst.append(CPAConstraint)

        rewards = np.zeros(num_timeStepIndex)
        history = {
            'historyBids': [],
            'historyAuctionResult': [],
            'historyImpressionResult': [],
            'historyLeastWinningCost': [],
            'historyPValueInfo': []
        }
        st = datetime.datetime.now()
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
        ed = datetime.datetime.now()
        time_cost.append((ed - st).total_seconds())
        all_reward = np.sum(rewards)
        all_cost = agent.budget - agent.remaining_budget
        cpa_real = all_cost / (all_reward + 1e-10)
        cpa_constraint = agent.cpa
        score = getScore_nips(all_reward, cpa_real, cpa_constraint)

        logger.info(f'Total Reward: {all_reward}')
        logger.info(f'Total Cost: {all_cost}')
        logger.info(f'CPA-real: {cpa_real}')
        logger.info(f'CPA-constraint: {cpa_constraint}')
        logger.info(f'Score: {score}')
        logger.info(f'Time Cost: {sum(time_cost)}')
        RewardLst.append(all_reward)
        CostLst.append(all_cost)
        cpa_realLst.append(cpa_real)
        cpa_constraintLst.append(cpa_constraint)
        scoreLst.append(score)
    df = pd.DataFrame(
        {
            "advertiserNumber": advertiserNumberLst,
            "advertiserCategoryIndex": advertiserCategoryIndexLst,
            "budget": budgetLst,
            "CPAConstraint": CPAConstraintLst,
            "Reward": RewardLst,
            "Cost": CostLst,
            "cpa_real": cpa_realLst,
            "cpa_constraint": cpa_constraintLst,
            "score": scoreLst
        }
    )
    print("Reward_sum: {} Cost_sum: {} score_sum: {}".format(sum(RewardLst), sum(CostLst), sum(scoreLst)))
    agent = PlayerBiddingStrategy()
    df.to_csv("./data/{}_test_result.csv".format(agent.name), index=False)


if __name__ == '__main__':
    run_test()
