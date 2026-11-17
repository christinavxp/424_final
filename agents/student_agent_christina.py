"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, LINES)
from constants import *
import numpy as np
import time


TIME_FOR_MOVE = 1.5 # We have 2s per move, but let's leave some breathing room
DUMMY_WIN_SCORE = 100
DUMMY_EVALUATION_SCORE = 5



class OutOfTime(Exception):
    """Raise inside minimax when we don't have time for another search"""

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.lines = None
        self.turn = 0
        self.deadline = 0.0

    def simulate(self,board, reserves, player, move):
        """Return copies of board and reserves after player plays move.

        Use this to simulate a move
        Note: We assume moves is from from get_legal_moves() so move should be legal
        """
        board, reserves = board.copy(), reserves.copy()

        # We use a reserve piece
        if move.src is None:
            reserves[player, move.size] -= 1 
        # We use a piece already on the board                     
        else:
            board[move.src[0], move.src[1], move.size] = EMPTY    
        board[move.dest[0], move.dest[1], move.size] = player
        return board, reserves

    def get_winning_lines(self,board):
        """
        Get a list of tuples. A tuple contains the flattened board index of a winning line
        eg: (0,0)(0,1)(0,2)(0,3) -> (0,1,2,3)
        """
        return [tuple(BOARD_SIZE * r + c for r, c in line) for line in LINES[WIN_LENGTH]
                          if all(board[r, c, SMALL] != OBSTACLE for r, c in line)]

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.
        """
        self.deadline = time.perf_counter() + TIME_FOR_MOVE
        self.player = player

        if self.lines is None:
            self.lines = self.get_winning_lines(board)

        moves = get_valid_moves(board, reserves, player)
        best_move = moves[0]
        ply = 2 * self.turn + player - 1    # as defined in README
        self.turn += 1
        remaning_ply = MAX_PLIES - ply + 1  # +1 because range exclude upper bound

        try:
            for search_depth in range(1, remaning_ply):
                values = []

                for move in moves:
                    child_board, child_reserves = self.simulate(board, reserves, player, move)
                    value = self.minimax(child_board,child_reserves,opponent,search_depth - 1,ply + 1)
                    values.append(value)

                ranked = sorted(zip(values, moves),key=lambda pair: pair[0],reverse=True)
                moves = [move for _, move in ranked]
                best_move = moves[0]

        except OutOfTime:
            pass  
       
        return best_move


    def minimax(self, board, reserves, to_move, ply_left, curr_ply):
        """
        to_move: which player plays next 
        """
        if time.perf_counter() > self.deadline:
            raise OutOfTime

        value = self.evaluate()

        # someone won
        if abs(value) == DUMMY_WIN_SCORE:
            # we want the win with less moves
            return value + ply_left if value > 0 else value - ply_left

        # draw
        if curr_ply >= MAX_PLIES:
            return 0

        # reached search depth
        if ply_left == 0:
            return value

        is_maximizing = (to_move == self.player)
        moves = get_valid_moves(board, reserves, to_move)

        # no more legal moves
        if not moves:
                return -DUMMY_WIN_SCORE - ply_left if is_maximizing else DUMMY_WIN_SCORE + ply_left

        if is_maximizing:
            best = float("-inf")

            for move in moves:
                child_board, child_reserves = self.simulate(board, reserves, to_move, move)
                value = self.minimax(child_board,child_reserves,3 - to_move,ply_left - 1,curr_ply + 1)
                best = max(best, value)
            return best

        else:
            best = float("inf")

            for move in moves:
                child_board, child_reserves = self.simulate(board, reserves, to_move, move)
                value = self.minimax(child_board,child_reserves,3 - to_move,ply_left - 1,curr_ply + 1)
                best = min(best, value)
            return best


    def evaluate(self):
        """
        placeholder
        """
        return DUMMY_EVALUATION_SCORE