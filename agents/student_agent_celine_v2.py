"""Student agent: edit ONLY this file.


The agent picks a move by looking ahead. It tries each of its moves, then each
reply the opponent could make, then its own next move, and so on. It assumes the
opponent always picks the reply that is worst for us (MINIMAX).

It can't look ahead to the end of the game, so it stops after a few moves and
gives the position a score using the EVALUATION FUNCTION

Tt skips moves that can't change the final choice using ALPHA-BETA PRUNING

It plays the best move using ITERATIVE DEEPENING

Sources: 
Textbook: Russell & Norvig, AIMA, "Adversarial Search and Games"
(Chapter 6 in the chapters PDF, Chapter 5 in the pseudocode PDF).
  - Minimax and alpha-beta pruning: Sec. 6.2.3, Fig. 6.7 (pseudocode PDF: Fig. 5.7)
  - Stopping early and scoring with an evaluation function: Sec. 6.3.1 and 6.3.2
  - Iterative deepening and trying the best move first: Sec. 6.3.2 and 6.2.4

Design Choices
-----------------------------------------------
1. The game-specific parts use the course helper functions (see play() below).
2. Faster wins score higher and faster losses score lower (see terminal_value()).
3. A player with no legal move loses (from the rules).
4. The scoring rule of thumb and its numbers are our own guess (see evaluate()).
5. We stop at 75% of the time limit to be safe.
6. We never crash: if anything goes wrong we still return a legal move.
8. The agent doesn't know about the 100-turn draw limit.
"""
from agents.agent import Agent
from store import register_agent
from helpers import (get_valid_moves, execute_move, check_winner,
                     copy_state, top_view, random_move, LINES)
from constants import OBSTACLE, STEP_TIME_LIMIT
import constants
import time

WIN = 100000        # score for a win (a loss is -WIN)
INF = 10 ** 9       # "infinity" in the textbook pseudocode
MAX_DEPTH = 40      # never look further ahead than this

# Draft 1 Scoring Rule:  how good is a line that has k of my pieces on top
# and none of the opponent's? More pieces = better. 
LINE_WEIGHTS = [0, 1, 5, 25, 0]


class TimeUp(Exception):
    """Used to stop the search when time is up."""
    pass


@register_agent("student_agent")  # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        self.me = 0            # my player number
        self.opp = 0           # the opponent's player number
        self.deadline = 0.0    # when to stop searching
        self.depth_limit = 1   # how many moves ahead we look right now

    # ---------------------------------------------------------------------------
    # EVALUATION FUNCTION (textbook Sec. 6.3.1)
    # Gives a position a score: high = good for me, low = good for the opponent.
    # We look at every possible winning line (row, column, diagonal):
    #   - a line with only my pieces on top is good for me (more pieces = better)
    #   - a line with only the opponent's pieces on top is bad for me
    #   - a line with both players' pieces, or the blocked square, is worth 0
    # ---------------------------------------------------------------------------
    def evaluate(self, board):
        owners, _ = top_view(board)   # who owns the top piece on each square
        own = owners.tolist()
        score = 0
        for line in LINES[constants.WIN_LENGTH]:
            mine = 0
            theirs = 0
            blocked = False
            for (r, c) in line:
                owner = own[r][c]
                if owner == self.me:
                    mine += 1
                elif owner == self.opp:
                    theirs += 1
                elif owner == OBSTACLE:
                    blocked = True
            if blocked:
                continue
            if theirs == 0:
                score += LINE_WEIGHTS[mine]
            elif mine == 0:
                score -= LINE_WEIGHTS[theirs]
        return score

    # ---------------------------------------------------------------------------
    # play(): the textbook's RESULT(state, move) = "what the board looks like after
    # this move". We use the course function execute_move, which changes the board
    # it is given, so we play on a copy and keep the original safe.
    # ---------------------------------------------------------------------------
    def play(self, board, reserves, player, move):
        b, r = copy_state(board, reserves)
        execute_move(b, r, player, move)
        return b, r

    # ---------------------------------------------------------------------------
    # terminal_value(): has someone won? (textbook: IS-TERMINAL and UTILITY)
    # Returns a score if the game is over, or None if it goes on.
    # check_winner already knows the rule about uncovering the opponent's line.
    # Design Choice : the score depends on how soon the game ends, so the agent
    # prefers quick wins and slow losses.
    # ---------------------------------------------------------------------------
    def terminal_value(self, board, mover, depth):
        winner = check_winner(board, mover)
        if winner == self.me:
            return WIN - depth
        if winner == self.opp:
            return -(WIN - depth)
        return None

    # ---------------------------------------------------------------------------
    # MAX-VALUE (textbook Fig. 6.7): it is MY turn, so pick the move with the
    # HIGHEST score.
    #   alpha = the best score I'm already sure to get elsewhere
    #   beta  = the best score the opponent is already sure to hold me to
    #   depth = how many moves we have looked ahead so far
    # ---------------------------------------------------------------------------
    def max_value(self, board, reserves, depth, alpha, beta):
        if time.perf_counter() > self.deadline:
            raise TimeUp                      # out of time: stop everything
        if depth >= self.depth_limit:         # looked far enough: just score it
            return self.evaluate(board)       # (textbook Sec. 6.3.2)
        moves = get_valid_moves(board, reserves, self.me)
        if not moves:                         # no legal move = I lose (game rule)
            return -(WIN - depth)
        v = -INF
        for move in moves:
            b, r = self.play(board, reserves, self.me, move)
            v2 = self.terminal_value(b, self.me, depth + 1)
            if v2 is None:                    # game not over: ask what the opponent does
                v2 = self.min_value(b, r, depth + 1, alpha, beta)
            if v2 > v:
                v = v2                        # keep the best score so far
            if v > alpha:
                alpha = v
            if v >= beta:                     # the opponent would never allow this
                return v                      # position, so skip the other moves
        return v

    # ---------------------------------------------------------------------------
    # MIN-VALUE (textbook Fig. 6.7): it is the OPPONENT's turn. We assume they pick
    # the move with the LOWEST score for us. Mirror image of max_value.
    # ---------------------------------------------------------------------------
    def min_value(self, board, reserves, depth, alpha, beta):
        if time.perf_counter() > self.deadline:
            raise TimeUp
        if depth >= self.depth_limit:
            return self.evaluate(board)
        moves = get_valid_moves(board, reserves, self.opp)
        if not moves:                         # opponent has no legal move = I win
            return WIN - depth
        v = INF
        for move in moves:
            b, r = self.play(board, reserves, self.opp, move)
            v2 = self.terminal_value(b, self.opp, depth + 1)
            if v2 is None:
                v2 = self.max_value(b, r, depth + 1, alpha, beta)
            if v2 < v:
                v = v2                        # keep the worst score for me so far
            if v < beta:
                beta = v
            if v <= alpha:                    # I already have a better option
                return v                      # elsewhere, so skip the other moves
        return v

    # ---------------------------------------------------------------------------
    # ALPHA-BETA-SEARCH (textbook Fig. 6.7): try each of my moves, score each one
    # with min_value, and remember which move scored best. (The textbook returns
    # the move from every function; we only keep track of it here at the top.)
    # ---------------------------------------------------------------------------
    def alpha_beta_search(self, board, reserves, moves):
        best_move = moves[0]
        best_value = -INF
        alpha = -INF
        beta = INF
        for move in moves:
            b, r = self.play(board, reserves, self.me, move)
            value = self.terminal_value(b, self.me, 1)
            if value is None:
                value = self.min_value(b, r, 1, alpha, beta)
            if value > best_value:
                best_value = value
                best_move = move
            if best_value > alpha:
                alpha = best_value
        return best_move, best_value

    # ---------------------------------------------------------------------------
    # step(): called by the game each turn. Look 1 move ahead, then 2, then 3, ...
    # until time is almost up (iterative deepening, textbook Sec. 6.3.2), and play
    # the best move from the deepest look-ahead we FINISHED.
    # ---------------------------------------------------------------------------
    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()
        self.me = player
        self.opp = opponent
        # Use only 75% of the time limit, to be safe.
        self.deadline = start + 0.75 * STEP_TIME_LIMIT

        moves = get_valid_moves(board, reserves, player)
        if not moves:
            return random_move(board, reserves, player)
        best_move = moves[0]                  # a legal move to fall back on

        try:
            for depth in range(1, MAX_DEPTH + 1):
                self.depth_limit = depth
                move, value = self.alpha_beta_search(board, reserves, moves)
                best_move = move              # this depth finished, so trust it
                if value > WIN // 2:          # we found a guaranteed win: stop
                    break
                # Try the best move first next time: pruning works better
                # (textbook Sec. 6.2.4).
                moves = [best_move] + [m for m in moves if m != best_move]
        except TimeUp:
            pass                              # time's up: keep the last finished result
        except Exception:
            pass                              # never crash: keep the best move so far

        return best_move
