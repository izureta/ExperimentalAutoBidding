import sys
import math


class PidController:
    def __init__(self, param, Kp, Ki, Kd, smooth_i, max_output, min_output):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.smooth_i = smooth_i
        self.max_output = max_output
        self.min_output = min_output
        self.default_param = param
        self.last_error = 0
        self.pre_signal = None
        self.cur_signal = {}

    @staticmethod
    def clac_error_p(actual_value, expect_value):
        return math.log(max(actual_value, 1e-7)) - math.log(max(expect_value, 1e-7))

    def clac_error_i(self, error_p, prev_error_i):
        return error_p + self.smooth_i * prev_error_i

    @staticmethod
    def clac_error_d(error_p, prev_error_p):
        return error_p - prev_error_p

    def calculate_error(self, actual_value, expect_value):
        self.cur_signal["actual_value"] = actual_value
        self.cur_signal["expect_value"] = expect_value
        error_p = self.clac_error_p(actual_value, expect_value)
        error_i = self.clac_error_i(error_p, self.pre_signal["error_i"])
        error_d = self.clac_error_d(error_p, self.pre_signal["error_p"])

        self.cur_signal["error_p"] = error_p
        self.cur_signal["error_i"] = error_i
        self.cur_signal["error_d"] = error_d
        return self.Kp * error_p + self.Ki * error_i + self.Kd * error_d

    def update(self, actual_value, expect_value, pos_relation=True):
        cur_signal = {
            "error_p": 0,
            "error_i": 0,
            "error_d": 0,
            "actual_value": actual_value,
            "expect_value": expect_value,
            "param": self.default_param
        }
        if self.pre_signal is None:
            self.pre_signal = cur_signal
            return cur_signal["param"]
        self.cur_signal = cur_signal
        error = self.calculate_error(actual_value, expect_value)
        pre_param = max(self.pre_signal["param"], 1e-12)
        pre_log_param = math.log(pre_param)
        if pos_relation:
            next_log_param = pre_log_param + error
        else:
            next_log_param = pre_log_param - error
        next_param = math.exp(next_log_param)
        if next_param > self.max_output:
            next_param = self.max_output
        elif next_param < self.min_output:
            next_param = self.min_output
        self.cur_signal["param"] = next_param
        self.pre_signal = self.cur_signal
        print("actual_value: {} expect_value: {} pre_param: {} next_param: {}".format(actual_value, expect_value, pre_param, next_param))
        return cur_signal["param"]
