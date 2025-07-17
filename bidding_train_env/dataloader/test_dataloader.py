import os
import numpy as np
import pandas as pd
import pickle
import warnings

warnings.filterwarnings('ignore')


class TestDataLoader:
    """
    Offline evaluation data loader.
    """

    def __init__(self, file_path):
        """
        Initialize the data loader.
        Args:
            file_path (str): The path to the training data file.

        """
        self.file_path = file_path
        self.raw_data_path = os.path.join(os.path.dirname(file_path), "raw_data.pickle")
        self.raw_data = self._get_raw_data()
        self.keys, self.test_dict = self._get_test_data_dict()

    def _get_raw_data(self):
        """
        Read raw data from a pickle file.

        Returns:
            pd.DataFrame: The raw data as a DataFrame.
        """
        if os.path.exists(self.raw_data_path):
            with open(self.raw_data_path, "rb") as file:
                return pickle.load(file)
        else:
            df = pd.read_csv(self.file_path)
            with open(self.raw_data_path, "wb") as file:
                pickle.dump(df, file)
            return df

    def _get_test_data_dict(self):
        """
        Group and sort the raw data

        Returns:
            list: A list of group keys.
            dict: A dictionary with grouped data.

        """
        grouped_data = self.raw_data.sort_values("time_step_index").groupby(["delivery_period_index", "advertiser_id", "budget", "cpc_upper", "cpc_lower", "max_time_step_index"])
        data_dict = {key: group for key, group in grouped_data}
        return list(data_dict.keys()), data_dict

    def mock_data(self, key):
        """
        Get training data based on delivery_period_index and advertiser_id, and construct the test data.
        """
        data = self.test_dict[key]
        p_values = data.groupby("time_step_index")["p_value"].apply(list).apply(np.array).to_dict()
        least_winning_costs = data.groupby("time_step_index")["least_winning_cost"].apply(list).apply(np.array).to_dict()
        pctrs = data.groupby("time_step_index")["pctr"].apply(list).apply(np.array).to_dict()
        time_step_index = sorted(p_values.keys())
        return time_step_index, p_values, least_winning_costs, pctrs


if __name__ == "__main__":
    pass
