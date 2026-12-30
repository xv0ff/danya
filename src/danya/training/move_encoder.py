import chess


class MoveEncoder:
    """
    Encode chess moves into the 8x8x73 action representation used by AlphaZero.

    The action space contains 4,672 possible actions:
        - 56 queen-like movement planes (8 directions x 7 distances)
        - 8 knight movement planes
        - 9 underpromotion planes (3 directions x 3 piece types)

    Each action is represented by a single integer:
        
        action = from_cell * 73 + plane

    The board is oriented so that the current player's pieces always move
    toward increasing ranks. This requires rotating the board 180 degrees
    when Black is to move.

    This implementation is loosely based on the AlphaZero paper:
    https://storage.googleapis.com/deepmind-media/DeepMind.com/Blog/alphazero-shedding-new-light-on-chess-shogi-and-go/alphazero_preprint.pdf#page=18
    """

    # Queen-like movement directions, ordered clockwise from North.
    # Each direction supports distances from 1 to 7 squares.
    QUEEN_DIRECTIONS = (
        (0, 1), (1, 1), (1, 0), (1, -1),
        (0, -1), (-1, -1), (-1, 0), (-1, 1)
    )

    # The eight possible knight movement offsets.
    KNIGHT_MOVES = (
        (1, 2), (2, 1), (2, -1), (1, -2),
        (-1, -2), (-2, -1), (-2, 1), (-1, 2)
    )

    # Relative file offsets for pawn underpromotions:
    # left, straight, and right.
    UNDERPROMOTION_FILES = (-1, 0, 1)

    # Supported underpromotion pieces. Queen promotions use a queen-like plane.
    UNDERPROMOTION_PIECES = (
        chess.KNIGHT,
        chess.BISHOP,
        chess.ROOK
    )

    @staticmethod
    def _orient_square(square: chess.Square, turn: chess.Color) -> chess.Square:
        """
        Orient a square from the perspective of the player whose turn it is.

        White's board orientation remains unchanged. Black's board is rotated
        180 degrees so that both players move toward increasing ranks.

        Args:
            square: The square to orient.
            turn: The color of the player whose turn it is.

        Returns:
            The square in the current player's board orientation.
        """

        return square if turn == chess.WHITE else 63 - square

    @classmethod
    def encode(cls, move: chess.Move, board: chess.Board) -> int:
        """
        Convert a chess move into a single integer action.

        The move is first oriented from the current player's perspective.
        Its displacement is then mapped to one of the 73 movement planes.

        Args:
            move: The move to encode.
            board: The board position before the move is played.

        Returns:
            An integer in the range [0, 4671] representing the move.
        """

        # Rotate the squares when Black is to move.
        from_sq = cls._orient_square(move.from_square, board.turn)
        to_sq = cls._orient_square(move.to_square, board.turn)

        # Convert the squares into file and rank coordinates.
        from_file = chess.square_file(from_sq)
        from_rank = chess.square_rank(from_sq)
        to_file = chess.square_file(to_sq)
        to_rank = chess.square_rank(to_sq)

        # Calculate the movement offset.
        dx = to_file - from_file
        dy = to_rank - from_rank

        # Map the move to one of the 9 underpromotion planes.
        if move.promotion in cls.UNDERPROMOTION_PIECES:
            direction = cls.UNDERPROMOTION_FILES.index(dx)
            piece = cls.UNDERPROMOTION_PIECES.index(move.promotion)
            plane = 64 + direction * 3 + piece

        # Map knight moves to planes 56-63.
        elif (dx, dy) in cls.KNIGHT_MOVES:
            plane = 56 + cls.KNIGHT_MOVES.index((dx, dy))

        # Map all other moves to the 56 queen-like movement planes.
        else:
            distance = max(abs(dx), abs(dy))
            direction = cls.QUEEN_DIRECTIONS.index((dx // distance, dy // distance))
            plane = direction * 7 + distance - 1

        # Convert the origin square into a row-major cell index.
        # The top-left square (a8) is cell 0.
        from_cell = (7 - from_rank) * 8 + from_file

        # Combine the origin cell and movement plane into one action.
        return from_cell * 73 + plane

    @classmethod
    def decode(cls, action: int, board: chess.Board) -> chess.Move:
        """
        Convert an integer action back into a chess move.

        The action is split into its origin cell and movement plane.
        The movement plane determines the destination offset and, when
        applicable, the underpromotion piece.

        Queen promotions are inferred when a pawn moves to its final rank.

        Args:
            action: The encoded action in the range [0, 4671].
            board: The board position before the decoded move is played.

        Returns:
            The corresponding chess.Move.
        """
        # Separate the origin cell from the movement plane.
        from_cell, plane = divmod(action, 73)

        # Convert the origin cell into row and file coordinates.
        rank, file = divmod(from_cell, 8)
        from_sq = chess.square(file, 7 - rank)

        promotion = None

        # Decode queen-like movement planes (0-55).
        if plane < 56:
            direction = plane // 7
            distance = plane % 7 + 1
            dx, dy = cls.QUEEN_DIRECTIONS[direction]

        # Decode knight movement planes (56-63).
        elif plane < 64:
            dx, dy = cls.KNIGHT_MOVES[plane - 56]
            distance = 1

        # Decode underpromotion planes (64-72).
        else:
            direction, piece = divmod(plane - 64, 3)
            promotion = cls.UNDERPROMOTION_PIECES[piece]
            dx = cls.UNDERPROMOTION_FILES[direction]
            dy = 1
            distance = 1

        # Calculate the destination square.
        to_file = file + dx * distance
        to_rank = (7 - rank) + dy * distance
        to_sq = chess.square(to_file, to_rank)

        # Restore the original board orientation.
        from_sq = cls._orient_square(from_sq, board.turn)
        to_sq = cls._orient_square(to_sq, board.turn)

        # Infer queen promotion, since queen promotions use regular
        # queen-like movement planes rather than underpromotion planes.
        piece = board.piece_at(from_sq)

        if (
            piece and
            piece.piece_type == chess.PAWN and
            chess.square_rank(to_sq) == (7 if board.turn == chess.WHITE else 0)
        ):
            promotion = promotion or chess.QUEEN

        return chess.Move(from_sq, to_sq, promotion)
