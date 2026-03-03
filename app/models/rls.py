import numpy as np

class RLS:
    def __init__(self, size, lambda_=1.0):
        self.size = size
        self.P = np.eye(size) * 1000
        self.I = np.eye(size)
        self.lambda_ = lambda_
        self.theta = np.zeros(size)

    def predict(self, X: np.ndarray) -> float:
        return np.dot(X, self.theta)

    def update(self, X: np.ndarray, y: float):
        X = X.reshape(-1, 1)
        X_T = X.T

        K = np.dot(self.P, X) / (self.lambda_ + np.dot(X_T, np.dot(self.P, X)))

        self.theta = self.theta + np.squeeze(K) * (y - np.dot(X_T, self.theta))
        self.P = (self.P - np.dot(K, X_T).dot(self.P)) / self.lambda_