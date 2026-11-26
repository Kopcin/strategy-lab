import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import pandas as pd
import gym
import ccxt  # Pobieranie danych z Binance
from collections import deque
import random
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import Input

# Funkcja pobierająca rzeczywiste dane ETH
def get_eth_data():
    binance = ccxt.binance()
    bars = binance.fetch_ohlcv('ETH/USDT', timeframe='1h', limit=5)
    df = pd.DataFrame(bars, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    return df['close'].values


# Prostsze i szybsze środowisko
class TradingEnv(gym.Env):
    def __init__(self, prices):
        self.prices = prices
        self.reset()

    def reset(self):
        self.current_step = 0
        self.cash = 10000  # Startowy kapitał
        self.shares = 0
        self.done = False
        return self.prices[self.current_step]

    def step(self, action):
        if self.done:
            return self.prices[self.current_step], 0, True, {}

        current_price = self.prices[self.current_step]
        reward = 0

        if action == 1 and self.cash >= current_price:  # Kupno
            self.shares = self.cash / current_price
            self.cash = 0
        elif action == 2 and self.shares > 0:  # Sprzedaż
            self.cash = self.shares * current_price
            reward = self.cash - 10000  # Zysk jako nagroda
            self.shares = 0

        self.current_step += 1
        if self.current_step >= len(self.prices) - 1:
            self.done = True

        return self.prices[self.current_step], reward, self.done, {}


# Sieć neuronowa DQN
class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=1000)
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.model = self.build_model()

    def build_model(self):
        model = Sequential([
            Input(shape=(self.state_size,)),
            Dense(24, activation='relu'),
            Dense(24, activation='relu'),
            Dense(self.action_size, activation='linear')
        ])
        model.compile(loss='mse', optimizer=Adam(learning_rate=0.001))
        return model

    def act(self, state):
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        q_values = self.model.predict(np.array([state]), verbose=0)
        return np.argmax(q_values[0])

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def replay(self):
        batch_size = 32
        if len(self.memory) < batch_size:
            return
        minibatch = random.sample(self.memory, batch_size)
        for state, action, reward, next_state, done in minibatch:
            target = reward
            if not done:
                target += self.gamma * np.amax(self.model.predict(np.array([next_state]), verbose=0)[0])
            target_f = self.model.predict(np.array([state]), verbose=0)
            target_f[0][action] = target
            self.model.fit(np.array([state]), target_f, epochs=1, verbose=0)
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay


# Trening agenta

def train_dqn(prices, episodes=10):
    env = TradingEnv(prices)
    agent = DQNAgent(state_size=1, action_size=3)

    for episode in range(episodes):
        state = env.reset()
        total_reward = 0
        while not env.done:
            action = agent.act(state)
            next_state, reward, done, _ = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            agent.replay()
        print(f"Epizod {episode + 1}/{episodes}, Zysk: {total_reward:.2f}, Epsilon: {agent.epsilon:.4f}")
    return agent


# Pobieranie prawdziwych danych
prices = get_eth_data()
agent = train_dqn(prices)

test_env = TradingEnv(prices)
state = test_env.reset()
done = False
while not done:
    action = agent.act(state)
    state, reward, done, _ = test_env.step(action)
    print(f"Akcja: {action}, Nagroda: {reward:.2f}")
