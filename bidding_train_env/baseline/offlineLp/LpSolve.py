import os
import numpy as np
import pandas as pd
import pulp
from pulp import HiGHS
import scipy.sparse
import scipy.sparse.linalg
from scipy import linalg


def calc_params():
    path = "data/traffic/bicb_training_data_folder/period-13-small.csv"
    df = pd.read_csv(path)
    all_lst = []
    for (advertiserNumber, budget, cpm_upper, cpm_lower), group in df.groupby(['advertiserNumber', "budget", "cpm_upper", "cpm_lower"]):
        model = pulp.LpProblem("Value_maximization_problem", sense=pulp.LpMaximize)
        N = len(group)
        # x = [pulp.LpVariable(str(i), lowBound=0, upBound=1, cat=pulp.LpBinary) for i in range(N)]
        # x = [pulp.LpVariable(str(i), lowBound=0, upBound=1, cat=pulp.LpBinary) for i in range(N)]
        # o_lst = []
        # c1_lst = []
        # c2_lst = []
        # c3_lst = []
        # for idx, row in enumerate(group.itertuples(index=True, name='Pandas')):
        #     o_lst.append((x[idx], row.pValue))
        #     c1_lst.append((x[idx], row.leastWinningCost))
        #     c2_lst.append((x[idx], row.leastWinningCost - cpm_upper))
        #     c3_lst.append((x[idx], row.leastWinningCost - cpm_lower))
        # o = pulp.LpAffineExpression(o_lst)
        # c1 = pulp.LpAffineExpression(c1_lst)
        # c2 = pulp.LpAffineExpression(c2_lst)
        # c3 = pulp.LpAffineExpression(c3_lst)
        # model += (o, "Value")
        # model += c1 <= budget
        # model += c2 <= 0
        # model += c3 >= 0
        #
        # # print(model)
        # model.solve(solver=HiGHS(msg=True, threads=os.cpu_count()))
        # # model.solve(pulp.PULP_CBC_CMD(msg=True, timeLimit=1200))
        # print("primal problem solved!")
        # ret_status = pulp.LpStatus[model.status]
        # print("Status:", ret_status)
        # cost = 0
        # reword = 0
        # pv = 0
        # for idx, row in enumerate(group.itertuples(index=True, name='Pandas')):
        #     if x[idx].value() > 0:
        #         cost += row.leastWinningCost
        #         reword += row.pValue
        #         pv += 1
        # print("budget {} cost {} reward {} pv {} cpv {} cpm_upper {} cpm_lower {}".format(budget, cost, reword, pv, cost/pv, cpm_upper, cpm_lower))
        # x_value = np.array([one.value() for one in x])
        # print(np.sum(x_value))
        # print("obj: {}".format(model.objective.value()))
        # print("c1: {}".format(c1.value()))
        # print("c2: {}".format(c2.value()))
        # print("c3: {}".format(c3.value()))
        model = pulp.LpProblem("Value_minimize_problem", sense=pulp.LpMinimize)
        R = [pulp.LpVariable(str(i), lowBound=0, cat=pulp.LpContinuous) for i in range(N)]
        p = pulp.LpVariable("p", lowBound=0, cat=pulp.LpContinuous)
        qu = pulp.LpVariable("qu", lowBound=0, cat=pulp.LpContinuous)
        ql = pulp.LpVariable("ql", lowBound=0, cat=pulp.LpContinuous)
        o_lst = [(p, budget)]
        c_lst = []
        for idx, row in enumerate(group.itertuples(index=True, name='Pandas')):
            o_lst.append((R[idx], 1.0))
            expression = row.leastWinningCost*p + (row.leastWinningCost - cpm_upper)*qu - (row.leastWinningCost - cpm_lower)*ql+R[idx]-cpm_upper*row.pValue
            c_lst.append(expression >= 0)
        o = pulp.LpAffineExpression(o_lst)
        model += (o, "Value")
        for c in c_lst:
            model += c
        model.solve(solver=HiGHS(msg=False, threads=os.cpu_count()))
        # model.solve(pulp.PULP_CBC_CMD(msg=True, timeLimit=1200))
        print("primal problem solved!")
        ret_status = pulp.LpStatus[model.status]
        print("Status:", ret_status)
        group["lp_bid"] = (cpm_upper*group["pValue"] + cpm_upper*qu.value() - cpm_lower*ql.value()) / (p.value() + qu.value() - ql.value())
        cost = 0
        reword = 0
        pv = 0
        for idx, row in enumerate(group.itertuples(index=True, name='Pandas')):
            if row.lp_bid >= row.leastWinningCost:
                cost += row.leastWinningCost
                reword += row.pValue
                pv += 1
        print("budget {} cost {} reward {} pv {} cpv {} cpm_upper {} cpm_lower {}".format(budget, cost, reword, pv,
                                                                                          cost / pv, cpm_upper,
                                                                                          cpm_lower))
        row = {
            "advertiserNumber": advertiserNumber,
            "budget": budget,
            "cost": cost,
            "reword": reword,
            "pv": pv,
            "cpv": cost / pv,
            "cpv_upper": cpm_upper,
            "cpv_lower": cpm_lower
        }
        all_lst.append(row)
    df = pd.DataFrame(all_lst)
    df.to_csv("data/traffic/bicb_training_data_folder/params.csv", index=False)


def main():
    calc_params()
    return
    B = 0.15 * 50000  # budget
    N = 500000  # pvs. 10min/10w
    C = 0.5  # bid
    c = np.array([B, 0.0] + [1] * N)
    wp = np.random.random(N) / 2 + 0.3
    ctr = np.random.random(N) / 10
    cvr = np.random.random(N) / 20
    model = pulp.LpProblem("Value_maximization_problem", sense=pulp.LpMaximize)
    x = [pulp.LpVariable(str(i), lowBound=0, upBound=1, cat='Continuous') for i in range(N)]
    o = pulp.LpAffineExpression([(x[i], C * ctr[i] * cvr[i]) for i in range(N)])
    c1 = pulp.LpAffineExpression([(x[j], ctr[j] * wp[j]) for j in range(N)])
    c2 = pulp.LpAffineExpression([(x[j], ctr[j] * (wp[j] - C)) for j in range(N)])
    model += o, "Value"
    model += c1 <= B
    model += c2 <= 0
    # model.solve(pulp.PULP_CBC_CMD(msg=0, timeLimit=1200))
    model.solve(solver=HiGHS(msg=True, threads=os.cpu_count()))
    print("primal problem solved!")
    ret_status = pulp.LpStatus[model.status]
    print("Status:", ret_status)


if __name__ == "__main__":
    main()
