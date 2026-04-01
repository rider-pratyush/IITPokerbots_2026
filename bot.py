from pkbot.actions import ActionFold, ActionCall, ActionCheck, ActionRaise, ActionBid
from pkbot.states import GameInfo, PokerState
from pkbot.base import BaseBot
from pkbot.runner import parse_args, run_bot
import random
import csv
import os
from collections import defaultdict
from itertools import combinations

try:
    import numpy as np
except ImportError:
    np = None


# ─── MODULE 1: Hand Evaluator ─────────────────────────────────────────────

RANK_MAP = {'2': 2, '3': 3, '4': 4, '5': 5, '6': 6, '7': 7, '8': 8,
            '9': 9, 'T': 10, 'J': 11, 'Q': 12, 'K': 13, 'A': 14}
SUIT_MAP = {'d': 0, 's': 1, 'c': 2, 'h': 3}
FULL_DECK = [r + s for r in '23456789TJQKA' for s in 'dshc']


def parse_card(c):
    return (RANK_MAP[c[0]], SUIT_MAP[c[1]])


def _eval5(cards):
    ranks = sorted([c[0] for c in cards], reverse=True)
    suits = [c[1] for c in cards]
    rank_counts = defaultdict(int)
    for r in ranks:
        rank_counts[r] += 1
    counts = sorted(rank_counts.items(), key=lambda x: (x[1], x[0]), reverse=True)
    is_flush = len(set(suits)) == 1
    unique_ranks = sorted(set(ranks), reverse=True)
    is_straight = False
    straight_high = 0
    if len(unique_ranks) == 5:
        if unique_ranks[0] - unique_ranks[4] == 4:
            is_straight = True
            straight_high = unique_ranks[0]
        elif unique_ranks == [14, 5, 4, 3, 2]:
            is_straight = True
            straight_high = 5
    if is_straight and is_flush:
        return (8, straight_high)
    if counts[0][1] == 4:
        return (7, counts[0][0], counts[1][0])
    if counts[0][1] == 3 and counts[1][1] == 2:
        return (6, counts[0][0], counts[1][0])
    if is_flush:
        return (5, tuple(ranks))
    if is_straight:
        return (4, straight_high)
    if counts[0][1] == 3:
        kickers = sorted([c[0] for c in counts[1:]], reverse=True)
        return (3, counts[0][0], tuple(kickers))
    if counts[0][1] == 2 and counts[1][1] == 2:
        pairs = sorted([counts[0][0], counts[1][0]], reverse=True)
        return (2, tuple(pairs), (counts[2][0],))
    if counts[0][1] == 2:
        kickers = sorted([c[0] for c in counts[1:]], reverse=True)
        return (1, counts[0][0], tuple(kickers))
    return (0, tuple(ranks))


def hand_rank(cards):
    parsed = [parse_card(c) for c in cards]
    if len(parsed) < 5:
        return (0, (0,))
    best = None
    for combo in combinations(parsed, 5):
        score = _eval5(combo)
        if best is None or score > best:
            best = score
    return best


# ─── MODULE 2: Equity Engine ──────────────────────────────────────────────

def preflop_strength(hand):
    r1 = RANK_MAP[hand[0][0]]
    r2 = RANK_MAP[hand[1][0]]
    s1 = hand[0][1]
    s2 = hand[1][1]
    base = (r1 + r2) / 30.0
    bonus = 0.0
    if r1 == r2:
        bonus += 0.15
    if s1 == s2:
        bonus += 0.05
    if abs(r1 - r2) <= 2:
        bonus += 0.04
    return max(0.0, min(1.0, base + bonus))


def chen_score(hand):
    r1 = RANK_MAP[hand[0][0]]
    r2 = RANK_MAP[hand[1][0]]
    s1, s2 = hand[0][1], hand[1][1]
    suited = s1 == s2
    hi, lo = max(r1, r2), min(r1, r2)
    pair = r1 == r2
    gap = hi - lo

    if pair:
        score = max(5, hi * 2)
    else:
        score = hi  
        if suited:
            score += 2
        # Gap penalty
        if gap == 1:
            score += 1
        elif gap == 2:
            score += 0
        elif gap == 3:
            score -= 1
        elif gap == 4:
            score -= 2
        else:
            score -= 4
        # Low card penalty
        if lo < 7:
            score -= 1
    return score


def fast_hand_strength(my_hand, board):
    
    if not board:
        return preflop_strength(my_hand)
    all_cards = list(my_hand) + list(board)
    our_rank = hand_rank(all_cards)
    cat = our_rank[0]
    if cat == 8:
        return 0.99
    elif cat == 7:
        return 0.97
    elif cat == 6:
        trip_rank = our_rank[1]
        return 0.87 + (trip_rank - 8) * 0.005
    elif cat == 5:
        top_flush = our_rank[1][0]
        return 0.79 + (top_flush - 10) * 0.01
    elif cat == 4:
        high = our_rank[1]
        return 0.73 + (high - 8) * 0.01
    elif cat == 3:
        trip_rank = our_rank[1]
        return 0.67 + (trip_rank - 8) * 0.01
    elif cat == 2:
        top_pair = our_rank[1][0]
        return 0.58 + (top_pair - 8) * 0.01
    elif cat == 1:
        pair_rank = our_rank[1]
        top_kicker = our_rank[2][0]
        base_eq = 0.33 + (pair_rank - 8) * 0.02 + (top_kicker - 8) * 0.005
        parsed_h = [parse_card(c) for c in my_hand]
        hand_ranks = [r for r, _ in parsed_h]
        if pair_rank in hand_ranks:
            base_eq += 0.06
        return max(0.20, min(base_eq, 0.58))
    else:
        high = our_rank[1][0]
        return max(0.10, min(0.15 + (high - 8) * 0.02, 0.32))


def monte_carlo_equity(my_hand, board, dead=None, n=150):
    if dead is None:
        dead = []
    known = set(my_hand) | set(board) | set(dead)
    remaining = [c for c in FULL_DECK if c not in known]
    needed = 5 - len(board)
    total_sample = needed + 2
    if total_sample > len(remaining):
        total_sample = len(remaining)
        if total_sample < 2:
            return 0.5
    wins = 0.0
    ties = 0.0
    for _ in range(n):
        sample = random.sample(remaining, total_sample)
        opp_hand = sample[:2]
        run_out = list(board) + sample[2:]
        my_score = hand_rank(list(my_hand) + run_out)
        opp_score = hand_rank(opp_hand + run_out)
        if my_score > opp_score:
            wins += 1
        elif my_score == opp_score:
            ties += 1
    return (wins + 0.5 * ties) / n


def equity_with_known_opp(my_hand, board, opp_cards, n=120):
    known = set(my_hand) | set(board) | set(opp_cards)
    remaining = [c for c in FULL_DECK if c not in known]
    needed_board = 5 - len(board)
    needed_opp = 2 - len(opp_cards)
    total_sample = needed_board + needed_opp
    if total_sample > len(remaining):
        total_sample = len(remaining)
    if total_sample < 0:
        total_sample = 0
    wins = 0.0
    ties = 0.0
    for _ in range(n):
        if total_sample > 0:
            sample = random.sample(remaining, total_sample)
        else:
            sample = []
        opp_extra = sample[:needed_opp]
        full_opp = list(opp_cards) + opp_extra
        run_out = list(board) + sample[needed_opp:]
        my_score = hand_rank(list(my_hand) + run_out)
        opp_score = hand_rank(full_opp + run_out)
        if my_score > opp_score:
            wins += 1
        elif my_score == opp_score:
            ties += 1
    return (wins + 0.5 * ties) / n


def _refresh_equity(my_hand, board, opp_shown, time_bank, cache=None):
    if cache is not None:
        cache_key = (tuple(sorted(my_hand)), tuple(sorted(board)), tuple(sorted(opp_shown)))
        if cache_key in cache:
            return cache[cache_key]
    if time_bank > 10:
        n = 250
    elif time_bank > 5:
        n = 150
    elif time_bank > 2:
        n = 100
    else:
        n = 60
    if opp_shown and len(opp_shown) > 0:
        result = equity_with_known_opp(my_hand, board, opp_shown, n=n)
    else:
        result = monte_carlo_equity(my_hand, board, n=n)
    if cache is not None:
        cache[cache_key] = result
    return result


# ─── MODULE 2b: Bucket Abstraction ───────────────────────────────────────

EQ_BOUNDS = [0.15, 0.25, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]


def equity_bucket(eq):
    for i, bound in enumerate(EQ_BOUNDS):
        if eq < bound:
            return i
    return 14


def wetness_bucket(wet):
    if wet < 0.30:
        return 0
    elif wet < 0.65:
        return 1
    else:
        return 2


def bucketize(eq, wet):
    return equity_bucket(eq) * 3 + wetness_bucket(wet)


# ─── MODULE 3: Board Texture ──────────────────────────────────────────────

def board_wetness(board):
    if not board:
        return 0.0
    parsed = [parse_card(c) for c in board]
    suits = [s for _, s in parsed]
    ranks = [r for r, _ in parsed]
    wet = 0.0
    suit_counts = defaultdict(int)
    for s in suits:
        suit_counts[s] += 1
    max_suit = max(suit_counts.values()) if suit_counts else 0
    if max_suit >= 3:
        wet += 0.6
    elif max_suit >= 2:
        wet += 0.3
    unique_ranks = sorted(set(ranks))
    if len(unique_ranks) >= 2:
        if unique_ranks[-1] - unique_ranks[0] <= 4:
            wet += 0.4
    return min(wet, 1.0)


# ─── MODULE 4: Opponent Model + Clustering ───────────────────────────────

CLUSTER_ADJUST = {
    #                  raise_thresh  bluff_freq  call_loosen  bid_scale
    'unknown':        (0.00,          0.35,       0.00,        1.0),
    'nit':            (-0.06,         0.55,       -0.02,       0.7),
    'station':        (0.04,          0.00,       0.02,        0.8),
    'maniac':         (0.06,          0.10,       0.04,        0.6),
    'bully':          (0.03,          0.05,       0.01,        0.5),
    
    'allin_machine':  (0.08,          0.00,      -0.05,        0.4),
    
    'passive':        (-0.12,         0.60,       -0.03,       0.9),
}


class OpponentModel:
    def __init__(self):
        self.bid_hist = defaultdict(float)
        self.recent_bids = []
        self.fold_count = 0
        self.auction_wins = 0
        self.auction_total = 0
        self.call_count = 0
        self.raise_count = 0
        self.hand_count = 0
        self.showdown_count = 0
        self.decay = 0.93
        self.flop_bets_faced = 0
        self.flop_folds = 0
        self.turn_bets_faced = 0
        self.turn_folds = 0
        self._cluster = 'unknown'
        self._cluster_updated_at = 0
       
        self.preflop_allin_count = 0
        self.preflop_raise_total = 0
        
        self.preflop_shove_count = 0   
        
        self.opp_preflop_raise_count = 0
       
        self.sb_steal_attempts = 0     
        
        self.postflop_checks = 0       
        self.postflop_bets = 0         
        self.postflop_folds = 0        

    def fold_to_steal_rate(self):
        """FIX 5: Fraction of times opp folds BB to our SB open-raise."""
        if self.sb_steal_attempts < 5:
            return 0.5  # neutral default before enough data
        return self.sb_steal_folds / self.sb_steal_attempts

    def passivity_score(self):
        """FIX 6/7: How passive the opp is postflop (0=very aggressive, 1=very passive)."""
        total = self.postflop_checks + self.postflop_bets + self.postflop_folds
        if total < 5:
            return 0.5  # neutral default
        
        passive = self.postflop_checks + self.postflop_folds
        return passive / total

    def update_bid(self, bid):
        for k in list(self.bid_hist.keys()):
            self.bid_hist[k] *= self.decay
        self.bid_hist[bid] += 1.0
        self.recent_bids.append(bid)
        if len(self.recent_bids) > 30:
            self.recent_bids = self.recent_bids[-30:]

    def mean_bid(self):
        if not self.recent_bids:
            return 30
        return sum(self.recent_bids) / len(self.recent_bids)

    def bid_variance(self):
        if len(self.recent_bids) < 3:
            return 50.0
        m = self.mean_bid()
        return sum((b - m) ** 2 for b in self.recent_bids) / len(self.recent_bids)

    def p_win_bid(self, our_bid):
        total = sum(self.bid_hist.values())
        if total < 3:
            return min(our_bid / 150.0, 0.90)
        win = sum(v for k, v in self.bid_hist.items() if k < our_bid)
        return win / total

    def p_tie_bid(self, our_bid):
        total = sum(self.bid_hist.values())
        if total < 3:
            return 0.05
        return self.bid_hist.get(our_bid, 0.0) / total

    def expected_opp_bid_below(self, our_bid):
        total_weight = sum(v for k, v in self.bid_hist.items() if k < our_bid)
        if total_weight == 0:
            return our_bid * 0.4
        return sum(k * v for k, v in self.bid_hist.items() if k < our_bid) / total_weight

    def fold_rate(self):
        if self.hand_count > 0:
            return self.fold_count / self.hand_count
        return 0.30

    def aggression(self):
        total_actions = self.raise_count + self.call_count + self.fold_count
        if total_actions == 0:
            return 0.3
        return self.raise_count / total_actions

    def showdown_rate(self):
        if self.hand_count == 0:
            return 0.5
        return self.showdown_count / self.hand_count

    def allin_rate(self):
       
        if self.hand_count < 5:
            return 0.0
        return self.preflop_shove_count / self.hand_count

    def opp_raise_freq(self):
        
        if self.hand_count < 5:
            return 0.3
        return self.opp_preflop_raise_count / self.hand_count

    def classify(self):
        
        if self.hand_count < 20:
            return 'unknown'
        if self.hand_count - self._cluster_updated_at < 15 and self._cluster != 'unknown':
            return self._cluster

        fr = self.fold_rate()
        agg = self.aggression()
        mb = self.mean_bid()
        allin_r = self.allin_rate()

       
        if allin_r > 0.25:
            cluster = 'allin_machine'
        elif mb > 40:
            cluster = 'bully'
        elif fr > 0.50:
            cluster = 'nit'
        elif agg > 0.45:
            cluster = 'maniac'
        elif fr < 0.25 and self.showdown_rate() > 0.50:
            cluster = 'station'
        elif self.passivity_score() > 0.75 and agg < 0.20:
            cluster = 'passive' 
        else:
            cluster = 'unknown'

        self._cluster = cluster
        self._cluster_updated_at = self.hand_count
        return cluster


# ─── MODULE 5a: Range-Conditioned Auction Solver ─────────────────────────

def card_hits_board(card, board):
    cr = RANK_MAP[card[0]]
    board_ranks = [RANK_MAP[c[0]] for c in board]
    board_suits = [c[1] for c in board]
    if cr in board_ranks:
        return True
    if board_suits.count(card[1]) >= 2:
        return True
    for br in board_ranks:
        if abs(cr - br) <= 2:
            return True
    return False


def _sampled_mc_equity(my_hand, board, opp_combo, n=40):
    known = set(my_hand) | set(board) | set(opp_combo)
    deck = [c for c in FULL_DECK if c not in known]
    need = 5 - len(board)
    if need <= 0:
        my_s = hand_rank(my_hand + board)
        opp_s = hand_rank(list(opp_combo) + board)
        if my_s > opp_s:
            return 1.0
        elif my_s < opp_s:
            return 0.0
        return 0.5
    wins = 0
    total = 0
    for _ in range(n):
        runout = random.sample(deck, need)
        full_board = board + runout
        my_s = hand_rank(my_hand + full_board)
        opp_s = hand_rank(list(opp_combo) + full_board)
        if my_s > opp_s:
            wins += 1
        elif my_s == opp_s:
            wins += 0.5
        total += 1
    return wins / total if total > 0 else 0.5


# ─── MODULE 7: Raise Sizing ───────────────────────────────────────────────

def size_raise(equity, pot, min_r, max_r, street):
    river_bonus = 0.15 if street == 'river' else 0.0
    if equity > 0.87:
        k = 1.10 + river_bonus
    elif equity > 0.74:
        k = 0.80 + river_bonus
    elif equity > 0.62:
        k = 0.60 + river_bonus
    else:
        k = 0.50
    target = int(pot * k)
    return max(min_r, min(target, max_r))


# ─── MODULE 6: Player ────────────────────────────────────────────────────

class Player(BaseBot):

    def __init__(self):
        self.opp_model = OpponentModel()
        self._equity = 0.5
        self._last_street = None
        self._won_auction = False
        self._opp_shown = []
        self._my_bid = 0
        self._pot_before_auction = 0
        self._equity_cache = {}
        self._auction_bid_inferred = False
        self._hand_seed = 0
        self._auction_log = []
        self._log_file = 'auction_data.csv'
        self._current_auction_state = None
        self._auction_model = None
        self._model_loaded = False
        self._pf_raise_count = 0
        self._pf_invested = 0
        self._pf_opp_tracked = False
        self._raised_from_sb = False
        self._we_are_sb = False

    def on_hand_start(self, game_info: GameInfo, current_state: PokerState) -> None:
        self._equity = preflop_strength(current_state.my_hand)
        self._last_street = 'pre-flop'
        self._won_auction = False
        self._opp_shown = []
        self._my_bid = 0
        self._pot_before_auction = 0
        self._equity_cache = {}
        self._auction_bid_inferred = False
        self._hand_seed = hash(tuple(sorted(current_state.my_hand)))
        self._pf_raise_count = 0
        self._pf_invested = 0
        self._pf_opp_tracked = False
        self._raised_from_sb = False
        self._we_are_sb = False  

    def on_hand_end(self, game_info: GameInfo, current_state: PokerState) -> None:
        self.opp_model.hand_count += 1
        final_street = current_state.street
        if current_state.payoff > 0 and final_street != 'river':
            self.opp_model.fold_count += 1
            if self._raised_from_sb and final_street == 'pre-flop':
                self.opp_model.sb_steal_folds += 1
        elif current_state.payoff != 0:
            self.opp_model.call_count += 1
        if final_street == 'river' and current_state.payoff != 0:
            self.opp_model.showdown_count += 1
        if self._raised_from_sb:
            self.opp_model.sb_steal_attempts += 1
        if self._current_auction_state is not None:
            s = self._current_auction_state
            s['final_payoff'] = current_state.payoff
            s['won_auction'] = 1 if self._won_auction else 0
            s['hand_id'] = self.opp_model.hand_count
            self._auction_log.append(s)
            self._current_auction_state = None
            if len(self._auction_log) >= 50:
                self._flush_logs()

    def _flush_logs(self):
        if not self._auction_log:
            return
        fields = ['hand_id', 'equity', 'pot', 'stack', 'wet',
                  'mean_bid', 'var_bid', 'our_bid', 'won_auction', 'final_payoff']
        file_exists = os.path.isfile(self._log_file)
        with open(self._log_file, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            if not file_exists:
                writer.writeheader()
            writer.writerows(self._auction_log)
        self._auction_log = []

    # ── Range-Conditioned Auction Solver Methods ─────────────────────────

    def build_weighted_range(self, my_hand, board):
        known = set(my_hand) | set(board)
        deck = [c for c in FULL_DECK if c not in known]
        cluster = self.opp_model.classify()
        all_combos = []
        for i in range(len(deck)):
            for j in range(i + 1, len(deck)):
                combo = (deck[i], deck[j])
                w = 1.0
                r1 = RANK_MAP[combo[0][0]]
                r2 = RANK_MAP[combo[1][0]]
                if cluster == 'nit':
                    if r1 < 8 and r2 < 8:
                        w *= 0.4
                elif cluster == 'maniac':
                    if r1 >= 10 or r2 >= 10:
                        w *= 1.3
                all_combos.append((combo, w))
        total_w = sum(w for _, w in all_combos)
        all_combos = [(c, w / total_w) for c, w in all_combos]
        all_combos.sort(key=lambda x: -x[1])
        sampled = all_combos[:12]
        s_total = sum(w for _, w in sampled)
        return [(c, w / s_total) for c, w in sampled]

    def ev_post_noinfo(self, R, my_hand, board, pot):
        total_ev = 0.0
        for opp_combo, weight in R:
            eq = _sampled_mc_equity(my_hand, board, opp_combo, n=25)
            total_ev += weight * eq * pot
        return total_ev

    def ev_post_info(self, R, my_hand, board, pot):
        card_probs = {}
        for combo, weight in R:
            for c in combo:
                card_probs[c] = card_probs.get(c, 0) + weight * 0.5
        top_cards = sorted(card_probs.items(), key=lambda x: -x[1])[:5]
        top_total = sum(p for _, p in top_cards)
        ev_total = 0.0
        for card, p_card in top_cards:
            conditioned = []
            total_cw = 0
            for combo, weight in R:
                if card in combo:
                    conditioned.append((combo, weight))
                    total_cw += weight
            if total_cw == 0:
                continue
            conditioned = [(c, w / total_cw) for c, w in conditioned]
            ev_card = self.ev_given_conditioned_range(conditioned, my_hand, board, pot, card)
            ev_total += (p_card / top_total) * ev_card
        return ev_total

    def ev_given_conditioned_range(self, Rc, my_hand, board, pot, known_card):
        total_ev = 0.0
        hits = card_hits_board(known_card, board)
        for combo, weight in Rc:
            eq = _sampled_mc_equity(my_hand, board, combo, n=25)
            if hits:
                eq *= 0.95
            else:
                eq *= 1.05
            eq = min(1.0, max(0.0, eq))
            total_ev += weight * eq * pot
        return total_ev

    def generate_candidate_bids(self, mb, my_chips):
        return sorted(set([
            0, int(0.2 * mb), int(0.4 * mb), int(0.6 * mb),
            int(0.8 * mb), int(1.0 * mb), int(0.15 * my_chips)
        ]))

    # ── Auction helper ────────────────────────────────────────────────────

    def _get_auction_move(self, game_info: GameInfo, current_state: PokerState):
        my_hand = current_state.my_hand
        board = current_state.board
        pot = current_state.pot
        my_chips = current_state.my_chips
        time_bank = game_info.time_bank

        if not self._model_loaded:
            self._model_loaded = True
            try:
                import joblib
                if os.path.isfile('auction_model.pkl'):
                    self._auction_model = joblib.load('auction_model.pkl')
            except Exception:
                pass

        eq = fast_hand_strength(my_hand, board)
        self._equity = eq
        wet = board_wetness(board)
        mb = self.opp_model.mean_bid()
        total_hist = sum(self.opp_model.bid_hist.values())

        use_solver = (pot >= 50 and time_bank > 6.0 and total_hist >= 5)

        if use_solver:
            R = self.build_weighted_range(my_hand, board)
            candidates = self.generate_candidate_bids(mb, my_chips)
            candidates = [max(0, min(b, my_chips)) for b in candidates]
            ev_ni = self.ev_post_noinfo(R, my_hand, board, pot)
            ev_i = self.ev_post_info(R, my_hand, board, pot)
            best_ev = -1e18
            best_bid = 0
            for b in candidates:
                p_win = self.opp_model.p_win_bid(b)
                C = self.opp_model.expected_opp_bid_below(b)
                ev = p_win * (ev_i - C) + (1 - p_win) * ev_ni
                if ev > best_ev:
                    best_ev = ev
                    best_bid = b
        elif self._auction_model is not None and np is not None and total_hist >= 5 and mb > 5:
            features = np.array([[
                eq, eq * (1.0 - eq), wet,
                pot / max(my_chips, 1),
                mb / max(my_chips, 1),
                self.opp_model.bid_variance()
            ]])
            alpha = float(self._auction_model.predict(features)[0])
            alpha = max(0.20, min(alpha, 0.80))
            best_bid = int(alpha * mb)
        elif total_hist >= 5 and mb > 30:
            tax_bid = int(mb * 0.50)
            max_safe = int(my_chips * 0.15)
            best_bid = min(tax_bid, max_safe)
        elif total_hist >= 5 and mb > 10:
            best_bid = int(mb * 0.9)
        else:
            best_bid = max(2, int(0.04 * pot))

        if self.opp_model.auction_total > 30:
            wr = self.opp_model.auction_wins / self.opp_model.auction_total
            if wr < 0.35:
                best_bid = int(best_bid * 1.3)
            if wr < 0.10 and self.opp_model.auction_total > 80:
                best_bid = int(best_bid * 1.3)

        best_bid = max(0, min(best_bid, my_chips))
        self._current_auction_state = {
            'equity': round(eq, 4), 'pot': pot, 'stack': my_chips,
            'wet': round(wet, 3), 'mean_bid': round(mb, 1),
            'var_bid': round(self.opp_model.bid_variance(), 1), 'our_bid': best_bid,
        }
        self._pot_before_auction = pot
        self._my_bid = best_bid
        return ActionBid(best_bid)

    # ── Main move dispatcher ──────────────────────────────────────────────

    def get_move(self, game_info: GameInfo, current_state: PokerState):
        try:
            return self._get_move_impl(game_info, current_state)
        except Exception:
            if current_state.can_act(ActionCheck):
                return ActionCheck()
            if current_state.can_act(ActionCall):
                return ActionCall()
            return ActionFold()

    def _get_move_impl(self, game_info: GameInfo, current_state: PokerState):
        street = current_state.street
        my_hand = current_state.my_hand
        board = current_state.board
        pot = current_state.pot
        my_chips = current_state.my_chips
        time_bank = game_info.time_bank
        cost = current_state.cost_to_call

        opp_cluster = self.opp_model.classify()
        adj = CLUSTER_ADJUST.get(opp_cluster, CLUSTER_ADJUST['unknown'])
        raise_adj, bluff_freq, call_loosen, bid_scale = adj

        # ── AUCTION STREET ────────────────────────────────────────────────
        if street == 'auction':
            try:
                return self._get_auction_move(game_info, current_state)
            except Exception:
                return ActionBid(0)

        # ── BETTING STREETS: equity refresh on street change ──────────────
        if street != self._last_street:
            try:
                revealed = getattr(current_state, 'opp_revealed_cards', [])
                if len(revealed) > 0:
                    self._won_auction = True
                    self._opp_shown = list(revealed)
                    self.opp_model.auction_total += 1
                    self.opp_model.auction_wins += 1
                else:
                    self.opp_model.auction_total += 1
            except Exception:
                self.opp_model.auction_total += 1

            try:
                auction_bids = getattr(current_state, 'auction_bids', None)
                if not self._auction_bid_inferred and auction_bids is not None:
                    _, opp_bid = auction_bids
                    self.opp_model.update_bid(opp_bid)
                    self._auction_bid_inferred = True
                elif not self._auction_bid_inferred:
                    estimated_opp_bid = max(0, self._my_bid - 1) if self._won_auction else self._my_bid + 5
                    self.opp_model.update_bid(estimated_opp_bid)
                    self._auction_bid_inferred = True
            except Exception:
                self._auction_bid_inferred = True

            try:
                if time_bank > 1.5:
                    self._equity = _refresh_equity(my_hand, board, self._opp_shown, time_bank, self._equity_cache)
                else:
                    self._equity = fast_hand_strength(my_hand, board)
                    if self._opp_shown:
                        self._equity = min(1.0, self._equity + 0.05)
            except Exception:
                self._equity = fast_hand_strength(my_hand, board)

            if not self._won_auction and len(self._opp_shown) == 0 and street in ('flop', 'turn', 'river'):
                wet_tmp = board_wetness(board)
                alpha = min(0.08 + 0.08 * wet_tmp + 0.05 * (pot / 1000.0), 0.18)
                self._equity *= (1.0 - alpha)

            self._last_street = street

        equity = self._equity

        # ── INFO-AWARE ADJUSTMENTS ────────────────────────────────────────
        info_adj = 0.0
        bluff_mult = 1.0
        if self._won_auction:
            info_adj = -0.05
            bluff_mult = 1.3
        elif not self._won_auction and street in ('flop', 'turn', 'river'):
            info_adj = +0.05
            bluff_mult = 0.3

        call_threshold = cost / (pot + cost) if (pot + cost) > 0 else 0.0
        raise_threshold = 0.62 + raise_adj + info_adj
        if self.opp_model.fold_rate() > 0.45:
            raise_threshold -= 0.04

        passivity = self.opp_model.passivity_score()
        if passivity > 0.75:
            raise_threshold -= 0.10   # bet with 50%+ equity vs very passive opps
        elif passivity > 0.60:
            raise_threshold -= 0.06   # bet with 54%+ equity vs moderately passive

        wet = board_wetness(board)

        if current_state.can_act(ActionRaise):
            min_r, max_r = current_state.raise_bounds
        else:
            min_r, max_r = 0, 0

        # ── PREFLOP: Complete rewrite with all-in war guard ───────────────
        if street == 'pre-flop':
            return self._preflop_action(
                current_state, my_hand, pot, my_chips, min_r, max_r, opp_cluster
            )

        # ── POST-FLOP: CAN CHECK ──────────────────────────────────────────
        if current_state.can_act(ActionCheck):
            # Opp checked to us — track as passive action for opp model
            if street in ('flop', 'turn', 'river'):
                self.opp_model.postflop_checks += 1
            if equity > raise_threshold and current_state.can_act(ActionRaise):
                if passivity > 0.70:
                    amt = max(min_r, min(int(pot * 0.70), max_r))  
                else:
                    amt = size_raise(equity, pot, min_r, max_r, street)
                return ActionRaise(amt)
            semi_bluff_thresh = 0.40 if passivity > 0.65 else 0.44
            if equity > semi_bluff_thresh and current_state.can_act(ActionRaise):
                hand_hash = hash(tuple(my_hand + board)) % 100
                effective_bluff_adj = min(effective_bluff * (1.0 + passivity), 0.65)
                if wet > 0.45 and hand_hash < int(effective_bluff_adj * 100):
                    semi_size = max(min_r, min(int(pot * 0.55), max_r))
                    return ActionRaise(semi_size)
           
            if self._won_auction and street == 'flop' and equity > 0.35 and current_state.can_act(ActionRaise):
                hand_hash = hash(tuple(my_hand + board)) % 100
                if hand_hash < 65:
                    cbet_size = max(min_r, min(int(pot * 0.55), max_r))
                    return ActionRaise(cbet_size)
            return ActionCheck()

        # ── POST-FLOP: FACING A BET ────────────────────────────────────────
       
        self.opp_model.postflop_bets += 1
        fold_adj = info_adj * 0.5
        effective_call_threshold = call_threshold + self._postflop_call_tightener(opp_cluster, street, pot, cost)

        if equity < effective_call_threshold - 0.03 + fold_adj:
            if current_state.can_act(ActionFold):
                self.opp_model.postflop_folds += 1
                return ActionFold()

        if equity > raise_threshold and current_state.can_act(ActionRaise):
            amt = size_raise(equity, pot, min_r, max_r, street)
            return ActionRaise(amt)

        if current_state.can_act(ActionCall):
            implied_adj = (0.04 + call_loosen) * wet if street in ('flop', 'turn') else 0.0
            if equity >= effective_call_threshold - implied_adj - 0.01:
                return ActionCall()
            if current_state.can_act(ActionFold):
                self.opp_model.postflop_folds += 1
                return ActionFold()
            return ActionCall()

        # Fallback
        if current_state.can_act(ActionFold):
            return ActionFold()
        if current_state.can_act(ActionCheck):
            return ActionCheck()
        return ActionCall()

    # ── PREFLOP LOGIC (extracted for clarity) ────────────────────────────

    def _preflop_action(self, current_state, my_hand, pot, my_chips, min_r, max_r, opp_cluster):
        pf_eq = fast_hand_strength(my_hand, [])
        score = chen_score(my_hand)
        cost = current_state.cost_to_call
        is_blind_complete = (cost <= 10)  # SB completing to BB

        if is_blind_complete and cost > 0:
            self._we_are_sb = True

        if cost > 10 and not getattr(self, '_pf_opp_tracked', False):
            self._pf_opp_tracked = True
            self.opp_model.preflop_raise_total += 1
            self.opp_model.opp_preflop_raise_count += 1
            if cost >= 1500:
                self.opp_model.preflop_allin_count += 1
                self.opp_model.preflop_shove_count += 1

        if cost >= 1500:
            allin_rate = self.opp_model.allin_rate()
            # Adaptive threshold: tighter vs tighter shove ranges
            if allin_rate > 0.25:          
                min_score = 12             
            elif allin_rate > 0.10:        
                min_score = 14             
            elif self.opp_model.preflop_raise_total >= 10:
                min_score = 16             
            else:
                min_score = 12             

            if score >= min_score:
                if current_state.can_act(ActionCall):
                    return ActionCall()
                if current_state.can_act(ActionRaise):
                    return ActionRaise(min_r)
            # Below threshold — fold to the shove
            if current_state.can_act(ActionFold):
                return ActionFold()
            return ActionCall()

        self._pf_raise_count = getattr(self, '_pf_raise_count', 0)

        if self._pf_raise_count >= 2 and pf_eq < 0.80:
            if current_state.can_act(ActionCall):
                return ActionCall()
            if current_state.can_act(ActionFold):
                return ActionFold()
            return ActionCall()

        if cost > 20:
            opp_raise_freq = self.opp_model.opp_raise_freq()
            if opp_raise_freq > 0.60:
                call_vs_raise_threshold = 0.48
                three_bet_threshold = 0.70
            elif opp_raise_freq > 0.35:
                call_vs_raise_threshold = 0.52
                three_bet_threshold = 0.74
            else:
                call_vs_raise_threshold = 0.55
                three_bet_threshold = 0.78

            if pf_eq >= three_bet_threshold and current_state.can_act(ActionRaise):
                raise_size = max(min_r, min(int(pot * 3.0), max_r))
                self._pf_raise_count += 1
                return ActionRaise(raise_size)
            elif pf_eq >= call_vs_raise_threshold:
                if current_state.can_act(ActionCall):
                    return ActionCall()
            if current_state.can_act(ActionFold):
                return ActionFold()
            return ActionCall()

        steal_rate = self.opp_model.fold_to_steal_rate()

        if is_blind_complete and current_state.can_act(ActionRaise):
            if steal_rate > 0.65:
                # Opp folds a lot → steal with any 2 cards (raise 100%)
                steal_raise = max(min_r, min(int(pot * 2.5), max_r))
                self._pf_raise_count += 1
                self._raised_from_sb = True
                return ActionRaise(steal_raise)
            elif steal_rate > 0.45 and pf_eq > 0.40:
                # Moderate fold rate → steal with decent hands
                steal_raise = max(min_r, min(int(pot * 2.5), max_r))
                self._pf_raise_count += 1
                self._raised_from_sb = True
                return ActionRaise(steal_raise)
            elif pf_eq > 0.70:
                # Standard open raise with strong hand even vs tight folders
                raise_size = max(min_r, min(int(pot * 2.5), max_r))
                self._pf_raise_count += 1
                self._raised_from_sb = True
                return ActionRaise(raise_size)
        elif not is_blind_complete and pf_eq > 0.70 and current_state.can_act(ActionRaise):
            # Non-SB open raise (BTN or positional) with strong hand
            raise_size = max(min_r, min(int(pot * 2.5), max_r))
            self._pf_raise_count += 1
            return ActionRaise(raise_size)

        # Call / complete BB (includes SB completing for 10 chips)
        if current_state.can_act(ActionCall):
            call_eq_threshold = 0.38 if not is_blind_complete else 0.35
            if pf_eq >= call_eq_threshold:
                return ActionCall()
            if is_blind_complete:
                # SB safety: completing for 10 chips is almost free, always call
                return ActionCall()
            if current_state.can_act(ActionFold):
                return ActionFold()
            return ActionCall()

        # BB option: check (free flop)
        if current_state.can_act(ActionCheck):
            return ActionCheck()

        # Final safety: never fold from SB if only completing
        if is_blind_complete and current_state.can_act(ActionCall):
            return ActionCall()

        return ActionFold()


    def _postflop_call_tightener(self, opp_cluster, street, pot, cost):
       
        if opp_cluster == 'allin_machine':
            base_tighten = 0.06
        elif opp_cluster in ('maniac', 'bully'):
            base_tighten = 0.04
        elif opp_cluster == 'unknown':
            base_tighten = 0.03
        else:
            base_tighten = 0.02

        if street == 'river':
            base_tighten += 0.03
        if pot > 0 and cost > pot * 0.8:
            base_tighten += 0.03

        return base_tighten


if __name__ == '__main__':
    run_bot(Player(), parse_args())