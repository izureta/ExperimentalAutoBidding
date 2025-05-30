import pandas as pd
import glob
import os


def main():
    file_folder_path = "./data/traffic"
    training_data_path = file_folder_path + "/" + "bicb_training_data_folder"
    os.makedirs(training_data_path, exist_ok=True)
    csv_files = glob.glob(os.path.join(file_folder_path, '*.csv'))
    print(csv_files)
    for csv_path in csv_files:
        print("开始处理文件：", csv_path)
        training_data_list = []
        df = pd.read_csv(csv_path)

        for (advertiserNumber, budget, CPAConstraint, advertiserCategoryIndex, deliveryPeriodIndex), group in df.groupby(["advertiserNumber", "budget", "CPAConstraint", "advertiserCategoryIndex", "deliveryPeriodIndex"]):
            group["budget"] = group["budget"] / 2
            group["cpm_upper"] = group["CPAConstraint"] / 1000
            group["cpm_lower"] = group["cpm_upper"] * 0.01
            for timeStepIndex, ts_group in group.groupby("timeStepIndex"):
                training_data_list.append(ts_group.sample(frac=0.1, random_state=1).reset_index(drop=True))
        csv_filename = os.path.basename(csv_path)
        trainData_filename = csv_filename.replace('.csv', '-small.csv')
        trainData_path = os.path.join(training_data_path, trainData_filename)
        training_data = pd.concat(training_data_list)
        training_data.to_csv(trainData_path, index=False)


if __name__ == "__main__":
    main()
