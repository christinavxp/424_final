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
5. We stop at 85% of the time limit to be safe.
6. We never crash: if anything goes wrong we still return a legal move.
8. The agent doesn't know about the 100-turn draw limit.
"""
from agents.agent import Agent
from store import register_agent
from helpers import (get_valid_moves, execute_move, check_winner,
                     copy_state, top_view, random_move, LINES, Move)
from constants import OBSTACLE, STEP_TIME_LIMIT, BOARD_SIZE, SMALL, MEDIUM, LARGE
import constants
import time

WIN = 100000        # score for a win (a loss is -WIN)
INF = 10 ** 9       # "infinity" in the textbook pseudocode
MAX_DEPTH = 40      # never look further ahead than this

# Draft 1 Scoring Rule:  how good is a line that has k of my pieces on top
# and none of the opponent's? More pieces = better. 
LINE_WEIGHTS = [0, 1, 10, 100, 0]
SIZE_BONUS = [0, 2, 10]

def find_top(board, Index1):
    for SIZE1 in (LARGE, MEDIUM, SMALL):
        valuereturn = board[3*Index1+SIZE1]
        if valuereturn != 0:
            return (valuereturn, SIZE1)
    return (0, -1)

def excecute_movelistvers(b, r, o, s, player, move):
    size = move[0]
    source = move[1]
    destination = move[2]
    if source == -1:
        r[3*(player-1)+size] = r[3*(player-1)+size]-1
    else:
        b[3*source+size] = 0
        o[source], s[source] = find_top(b, source)
    b[3*destination+size] = player
    o[destination] = player
    s[destination] = size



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
        self.possiblelines = None #the lines that can yield a potential win right now
        self.firstmoveindicator = False
    #Redefine key helper functions, to accomodate for python array change
    def move_arrayvers(self, movetuple):
        fromindex = movetuple[1]
        toindex= movetuple[2]
        sizeofpiece = movetuple[0]
        sourcerow = int(fromindex/4)
        sourcecolumn = fromindex%4
        source = (sourcerow, sourcecolumn)
        destinationrow = int(toindex/4)
        destinationcolumn = toindex%4
        destination = (destinationrow, destinationcolumn)
        if fromindex == -1:
            source = None
        return(Move(source, destination, sizeofpiece))
    
    def get_valid_movesarrayvers(self, o, s, r, player):
        moves = []
        for i in (SMALL, MEDIUM, LARGE):
            if r[3*(player-1)+i]<1:
                continue
            for j in range(0, 16):
                if o[j] != OBSTACLE and s[j]<i:
                    moves.append((i, -1, j))
        if constants.ALLOW_MOVES == True:
            for i in range(0,16):
                if o[i] != player:
                    continue
                size = s[i]
                for j in range(0, 16):
                    if j != i:
                        if  o[j] != OBSTACLE and s[j]<size:
                            moves.append((size, i, j))
        return moves

            
    # ---------------------------------------------------------------------------
    # EVALUATION FUNCTION (textbook Sec. 6.3.1)
    # Gives a position a score: high = good for me, low = good for the opponent.
    # We look at every possible winning line (row, column, diagonal):
    #   - a line with only my pieces on top is good for me (more pieces = better)
    #   - a line with only the opponent's pieces on top is bad for me
    #   - a line with both players' pieces, or the blocked square, is worth 0
    # ---------------------------------------------------------------------------
    def evaluate(self, o, s):
        score = 0 
        LineList = self.possiblelines
        
        for line in LineList:
            Contested = False
            MyScore = 0
            OpponentScore = 0
            MySizeBonus = 0
            OpponentSizeBonus = 0
            for j in range(0, BOARD_SIZE):
                Owner = o[line[j]]
                Size = s[line[j]]
                if Owner == self.me and OpponentScore == 0:
                    MyScore = MyScore+1
                    MySizeBonus = MySizeBonus + SIZE_BONUS[Size]
                elif Owner == self.opp and MyScore == 0:
                    OpponentScore = OpponentScore+1
                    OpponentSizeBonus = OpponentSizeBonus + SIZE_BONUS[Size]
                elif (Owner == self.opp and MyScore != 0) or (Owner == self.me and OpponentScore != 0) :
                    Contested = True
                    break
            if Contested == True:
                continue
            else:
                if MyScore == 0:
                    score = score - LINE_WEIGHTS[OpponentScore]-OpponentSizeBonus
                if OpponentScore == 0:
                    score = score + LINE_WEIGHTS[MyScore]+MySizeBonus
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
    
    def playlists(self, movetuple, player,  b, r, o, s):
        #b, r = copy_state(board, reserves) make copies of the lists I'm passing in as well
        size, source, destination = movetuple
        bcopy = b[:]
        rcopy = r[:]
        ocopy = o[:]
        scopy = s[:]
        #Next, mimic the actions of execute_move(b, r, player, move)
        excecute_movelistvers(bcopy, rcopy, ocopy, scopy, player, movetuple)
        return bcopy, rcopy, ocopy, scopy

    def check_winnerlistvers(self, o, lastmover):
        otherplayer = 3-lastmover
        MoverWon = False
        for line in self.possiblelines: 
            AssumedWinner = o[line[0]]
            if AssumedWinner not in [1, 2]:
                continue

            WinnerFound = True
            FirstMoveMade = False
            for Index in line:
                if o[Index] != AssumedWinner:
                    WinnerFound = False
                    break
            if WinnerFound == True and AssumedWinner == otherplayer:
                return AssumedWinner
            elif WinnerFound == True:
                MoverWon = True
        if MoverWon == True:
            return lastmover
        return 0  
    
    def terminalvaluelistvers(self, o, lastmover, depth):
        Winner = self.check_winnerlistvers(o, lastmover)
        if Winner == self.me:
            return WIN-depth
        elif Winner == self.opp:
            return -(WIN-depth)
        else:
            return None
        
    def order(self, b, r, o, s, largest, depth, player):
        children = []
        sortvalue = INF
        validmoves = self.get_valid_movesarrayvers(o, s, r, player)
        for moves in validmoves:
            bcopy, rcopy, ocopy, scopy = self.playlists(moves, player, b, r, o, s)
            terminalvalue = self.terminalvaluelistvers(ocopy, player, depth+1)
            if terminalvalue != None:
                if terminalvalue>0 and largest == True:
                    return 1, terminalvalue, None
                if terminalvalue<0 and largest == False:
                    return 1, terminalvalue,None
            if terminalvalue != None:
                sortvalue = INF
            else:
                positionscore = self.evaluate(ocopy, scopy)
                if largest == True:
                    sortvalue = -positionscore
                else:
                    sortvalue = positionscore
            movenumber = len(children)
            children.append((sortvalue, movenumber, terminalvalue, bcopy, rcopy, ocopy, scopy))
        children.sort()
        return 0, None, children
    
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
    def max_value(self, b, r, o, s, depth, alpha, beta):
        returnvalue = -(WIN-depth)
        if time.perf_counter() > self.deadline:
            raise TimeUp                      # out of time: stop everything
        if depth >= self.depth_limit:         # looked far enough: just score it
            return self.evaluate(o, s)       # (textbook Sec. 6.3.2)
        remainingmoves = self.depth_limit-depth 
        if remainingmoves>=2:
            windicator, value, children = self.order(b, r, o, s, True, depth, self.me)
            if windicator == 1:
                return value
            if children == []:
                return returnvalue
            else:
                v = -INF
                for c in children:
                    sortvalue, movenumber, v2, bcopy, rcopy, ocopy, scopy = c
                    if v2 is  None:
                        v2 = self.min_value(bcopy, rcopy, ocopy, scopy, depth+1, alpha, beta)
                    if v2>v:
                        v = v2
                    if v>alpha:
                        alpha = v
                    if v>=beta:
                        return v
                return v     


        
        moves = self.get_valid_movesarrayvers(o,s, r, self.me)

        if not moves:                         # no legal move = I lose (game rule)
            return -(WIN - depth)
        v = -INF
        for move in moves:
            bcopy, rcopy, ocopy, scopy = self.playlists(move, self.me, b,r, o, s)

            v2 = self.terminalvaluelistvers(ocopy, self.me, depth + 1)
            if v2 is not None and v2>0:
                return v2 
            if v2 is None:                    # game not over: ask what the opponent does
                v2 = self.min_value(bcopy, rcopy, ocopy, scopy, depth + 1, alpha, beta)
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
    def min_value(self, b, r, o, s, depth, alpha, beta):
        returnvalue = WIN-depth
        if time.perf_counter() > self.deadline:
            raise TimeUp
        if depth >= self.depth_limit:
            return self.evaluate(o, s)
        remainingmoves = self.depth_limit-depth 
        if remainingmoves>=2:
            windicator, value, children = self.order(b, r, o, s, False, depth, self.opp)
            if windicator == 1:
                return value
            if children == []:
                return returnvalue
            else:
                v = INF
                for c in children:
                    sortvalue, movenumber, v2, bcopy, rcopy, ocopy, scopy = c
                    if v2 is  None:
                        v2 = self.max_value(bcopy, rcopy, ocopy, scopy, depth+1, alpha, beta)
                    if v2<v:
                        v = v2
                    if v<beta:
                        beta = v
                    if v<=alpha:
                        return v
                return v
        moves = self.get_valid_movesarrayvers(o,s, r , self.opp)
        if not moves:                         # opponent has no legal move = I win
            return WIN - depth
        v = INF
        for move in moves:
            bcopy, rcopy, ocopy, scopy = self.playlists(move, self.opp, b, r, o, s)

            v2 = self.terminalvaluelistvers(ocopy, self.opp, depth + 1)
            if v2 is not None and v2<0:
                return v2
            if v2 is None:
                v2 = self.max_value(bcopy, rcopy, ocopy, scopy, depth + 1, alpha, beta)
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
    def alpha_beta_search(self, b, r,o, s, moves):
        best_move = moves[0]
        best_value = -INF
        alpha = -INF
        beta = INF
        #scorelist = []
        for move in moves:
            bcopy, rcopy, ocopy, scopy = self.playlists(move, self.me, b, r, o, s)
            value = self.terminalvaluelistvers(ocopy, self.me, 1)
            if value is None:
                value = self.min_value(bcopy, rcopy, ocopy, scopy, 1, alpha, beta)
            #scorelist.append(value)
            if value > best_value:
                best_value = value
                best_move = move
            if best_value > alpha:
                alpha = best_value
       # self.lastdepthscores = scorelist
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
        #Convert numpy lists into the python's built in arrays to avoid overhead costs per numpy operation
        #Initialize dimensions for the flat arrays
        b = [0]*48
        r = [0]*6
        o = [0]*16
        s = [0]*16
        owners, sizes = top_view(board)
        for i in range(0, BOARD_SIZE):
            for j in range(0, BOARD_SIZE):
                for k in range(0, 3):
                    valueadd = int(board[i, j, k])
                    b[i*12+3*j+k] = valueadd
        for i in range(0, 2):
            for j in range(0, 3):
                r[3*i+j] = int(reserves[i+1, j])
        for i in range(0, BOARD_SIZE):
            for j in range(0, BOARD_SIZE):
                o[4*i+j] = int(owners[i,j])
                s[4*i+j] = int(sizes[i, j])

        if self.firstmoveindicator == False:
            self.firstmoveindicator = True
            AllLines = LINES[constants.WIN_LENGTH]
            self.possiblelines = []
            for Lines in AllLines:
                IsObstacleIndicator = False
                PossibleAddition = []
                for (row, column) in Lines:
                    IndexAdd = 4*row + column
                    if b[IndexAdd*3] == 3:
                        IsObstacleIndicator = True
                    if IsObstacleIndicator == True:
                        break
                    else:
                        PossibleAddition.append(IndexAdd)
                if IsObstacleIndicator == False:
                    self.possiblelines.append(PossibleAddition)

               
        # Use only 85% of the time limit, to be safe.
        
        self.deadline = start + 0.85 * STEP_TIME_LIMIT
       
        moves = self.get_valid_movesarrayvers(o, s, r, player)
        
        if not moves:
            return random_move(board, reserves, player)
        best_move = moves[0]                  # a legal move to fall back on

        try:
            for depth in range(1, MAX_DEPTH + 1):
                self.depth_limit = depth
                move, value = self.alpha_beta_search(b, r, o,s, moves)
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
        #print(self.name, "depth", self.depth_limit-1)
        return self.move_arrayvers(best_move)
    