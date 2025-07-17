import numpy as np
import math
import logging
import datetime
import pandas as pd
from tqdm import tqdm
from bidding_train_env.dataloader.test_dataloader import TestDataLoader
from bidding_train_env.environment.offline_env import OfflineEnv

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(name)s] [%(filename)s(%(lineno)d)] [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def get_penalty_score(lamda, cpc_real, cpc_lower, cpc_upper):
    if cpc_real < cpc_lower:
        exr = max(0, cpc_lower / cpc_real - 1)
    else:
        exr = max(0, cpc_real / cpc_upper - 1)
    return (lamda ** exr) - 1


def run_test(strategy):
    """
    offline evaluation
    """

    data_loader = TestDataLoader(file_path="./data/bidding_period_5.csv")
    env = OfflineEnv()

    keys, test_dict = data_loader.keys, data_loader.test_dict
    advertiser_id_st = []
    budget_lst = []
    cpc_upper_lst = []
    cpc_lower_lst = []
    reward_lst = []
    cost_lst = []
    click_lst = []
    cpc_real_lst = []
    score_lst = []
    time_cost = []

    for key in tqdm(keys):
        delivery_period_index, advertiser_id, budget, cpc_upper, cpc_lower, max_time_step_index = key
        agent = strategy(budget=budget, max_ts=max_time_step_index, advertiser_id=advertiser_id, cpc_upper=cpc_upper, cpc_lower=cpc_lower)
        print(agent.name)
        print("evaluating key {}".format(key))
        time_step_index_lst, p_values, least_winning_costs, pctrs = data_loader.mock_data(key)
        rewards = np.zeros(len(time_step_index_lst))
        clicks = np.zeros(len(time_step_index_lst))
        history = {
            "historyBids": [],
            "historyAuctionResult": [],
            "historyImpressionResult": [],
            "historyLeastWinningCost": [],
            "historyPValueInfo": []
        }
        st = datetime.datetime.now()
        for idx, timeStep_index in enumerate(time_step_index_lst):
            logger.info(f"Timestep Index: {timeStep_index + 1} Begin")

            p_value = p_values[timeStep_index]
            least_winning_cost = least_winning_costs[timeStep_index]
            pctr = pctrs[timeStep_index]

            if agent.remaining_budget < env.min_remaining_budget:
                bid = np.zeros(p_value.shape[0])
            else:
                bid = agent.bidding(timeStep_index, p_value, history["historyPValueInfo"],
                                    history["historyBids"],
                                    history["historyAuctionResult"], history["historyImpressionResult"],
                                    history["historyLeastWinningCost"])

            tick_value, tick_cost, tick_click, tick_status = env.simulate_ad_bidding(p_value, pctr, bid, least_winning_cost)

            # Handling over-cost (a timestep costs more than the remaining budget of the bidding advertiser)
            over_cost_ratio = max((np.sum(tick_cost) - agent.remaining_budget) / (np.sum(tick_cost) + 1e-4), 0)
            while over_cost_ratio > 0:
                pv_index = np.where(tick_status == 1)[0]
                N = math.ceil(len(pv_index) * over_cost_ratio)
                dropped_pv_index = pv_index[-N:]
                bid[dropped_pv_index] = 0
                tick_value, tick_cost, tick_click, tick_status = env.simulate_ad_bidding(p_value, pctr, bid,
                                                                                              least_winning_cost)
                over_cost_ratio = max((np.sum(tick_cost) - agent.remaining_budget) / (np.sum(tick_cost) + 1e-4), 0)
            agent.remaining_budget -= np.sum(tick_cost)
            rewards[idx] = np.sum(tick_value)
            clicks[idx] = np.sum(tick_click)
            tem_history_p_value_info = [(p_value[i], 0.0) for i in range(p_value.shape[0])]
            history["historyPValueInfo"].append(np.array(tem_history_p_value_info))
            history["historyBids"].append(bid)
            history["historyLeastWinningCost"].append(least_winning_cost)
            tem_auction_result = np.array(
                [(tick_status[i], tick_click[i], tick_cost[i]) for i in range(tick_status.shape[0])])
            history["historyAuctionResult"].append(tem_auction_result)
            tem_impression_result = np.array([(tick_value[i], tick_value[i]) for i in range(p_value.shape[0])])
            history["historyImpressionResult"].append(tem_impression_result)
            logger.info(f"Timestep Index: {timeStep_index + 1} End")
        ed = datetime.datetime.now()
        time_cost.append((ed - st).total_seconds())
        all_reward = np.sum(rewards)
        all_cost = agent.budget - agent.remaining_budget
        all_click = np.sum(clicks)
        cpc_real = all_cost / (all_click + 1e-10)
        cpc_upper = agent.cpc_upper
        cpc_lower = agent.cpc_lower
        penalty_score = get_penalty_score(100, cpc_real, cpc_lower, cpc_upper)

        logger.info(f"Total Reward: {all_reward}")
        logger.info(f"Total Cost: {all_cost}")
        logger.info(f"Total Click: {all_click}")
        logger.info(f"CPC-real: {cpc_real}")
        logger.info(f"CPC-upper: {cpc_upper}")
        logger.info(f"CPC-lower: {cpc_lower}")
        logger.info(f"Penalty score: {penalty_score}")
        logger.info(f"Time Cost: {sum(time_cost)}")
        advertiser_id_st.append(advertiser_id)
        budget_lst.append(budget)
        reward_lst.append(all_reward)
        cost_lst.append(all_cost)
        click_lst.append(all_click)
        cpc_real_lst.append(cpc_real)
        cpc_upper_lst.append(cpc_upper)
        cpc_lower_lst.append(cpc_lower)
        score_lst.append(penalty_score)
    df = pd.DataFrame(
        {
            "advertiser_id": advertiser_id_st,
            "budget": budget_lst,
            "cpc_upper": cpc_upper_lst,
            "cpc_lower": cpc_lower_lst,
            "reward": reward_lst,
            "cost": cost_lst,
            "click": click_lst,
            "cpc_real": cpc_real_lst,
            "score": score_lst
        }
    )
    print("Reward_sum: {} Cost_sum: {} score_sum: {}".format(sum(reward_lst), sum(cost_lst), sum(score_lst)))
    agent = strategy()
    df.to_csv("./data/{}_test_result.csv".format(agent.name), index=False)


if __name__ == "__main__":
    pass
