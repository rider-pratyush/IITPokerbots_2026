# 🃏 PokerBot – Advanced AI Poker Agent

An intelligent poker-playing bot built for competitive environments using **hand evaluation, equity estimation, opponent modeling, and adaptive strategies**. This bot is designed to perform efficiently under time constraints while exploiting opponent tendencies.

---

## 🚀 Features

- ♠️ **Hand Evaluation Engine**
  - Supports full 5-card ranking logic (pairs → straight flush)
  - Efficient combination-based evaluation

- 📊 **Equity Estimation**
  - Fast heuristic evaluation
  - Monte Carlo simulations for deeper accuracy
  - Adaptive sampling based on time constraints

- 🧠 **Opponent Modeling**
  - Tracks opponent tendencies:
    - Aggression
    - Fold rate
    - All-in frequency
  - Classifies opponents into clusters:
    - `nit`, `maniac`, `bully`, `station`, `passive`, `allin_machine`

- 🎯 **Auction Strategy**
  - Uses:
    - Expected Value (EV) computation
    - Range-conditioned modeling
  - Optional ML-based bidding (via trained model)

- 🌊 **Board Texture Analysis**
  - Detects "wet" vs "dry" boards
  - Adjusts betting and bluffing strategies accordingly

- ⚡ **Adaptive Strategy System**
  - Dynamic thresholds based on:
    - Opponent type
    - Game stage
    - Pot odds

---

## 🧩 Problem Statement

This bot is designed for a **competitive poker AI environment** where:

- Players compete in a **Texas Hold’em variant**
- Includes an **auction phase** to gain information advantage
- Decisions must be made under:
  - **Incomplete information**
  - **Time constraints**
  - **Adaptive opponents**

### Objective:
Maximize expected chip gain by:
- Making optimal betting decisions
- Exploiting opponent weaknesses
- Managing uncertainty effectively

---
## 🏗️ Architecture Overview

```text
PokerBot
│
├── 🧠 Core Engine
│   └── Player (Main Decision Controller)
│
├── 🃏 Hand Evaluation Module
│   ├── parse_card()
│   ├── _eval5()
│   └── hand_rank()
│
├── 📊 Equity Engine
│   ├── preflop_strength()
│   ├── chen_score()
│   ├── fast_hand_strength()
│   ├── monte_carlo_equity()
│   └── equity_with_known_opp()
│
├── 🌊 Board Analysis
│   └── board_wetness()
│
├── 🧠 Opponent Modeling
│   └── OpponentModel
│       ├── fold_rate()
│       ├── aggression()
│       ├── classify()
│       └── behavioral tracking
│
├── 🎯 Auction System
│   ├── build_weighted_range()
│   ├── ev_post_noinfo()
│   ├── ev_post_info()
│   └── bid strategy logic
│
├── 🎲 Strategy Layer
│   ├── Preflop Strategy
│   ├── Postflop Decision Logic
│   ├── Bluffing & Value Betting
│   └── Opponent-based Adjustments
│
├── 📏 Raise Sizing
│   └── size_raise()
│
├── 📦 Bucketization (Abstraction)
│   ├── equity_bucket()
│   ├── wetness_bucket()
│   └── bucketize()
│
└── ⚙️ Utilities & Logging
    ├── Monte Carlo cache
    ├── Auction logging (CSV)
    └── Model loading (ML support)

