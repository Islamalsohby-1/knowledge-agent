Coordinate = tuple[int, int]


def valid_neighbors_8(
    position: Coordinate, rows: int, cols: int
) -> list[Coordinate]:
    if type(rows) is not int or rows <= 0:
        raise ValueError(f"rows must be a positive integer, got {rows!r}")
    if type(cols) is not int or cols <= 0:
        raise ValueError(f"cols must be a positive integer, got {cols!r}")

    if (
        not isinstance(position, tuple)
        or len(position) != 2
        or any(type(value) is not int for value in position)
    ):
        raise ValueError(f"Invalid grid position: {position}")

    row, col = position
    if not (0 <= row < rows and 0 <= col < cols):
        raise ValueError(f"Position outside grid: {position}")

    return [
        (row + row_offset, col + col_offset)
        for row_offset in (-1, 0, 1)
        for col_offset in (-1, 0, 1)
        if (row_offset, col_offset) != (0, 0)
        and 0 <= row + row_offset < rows
        and 0 <= col + col_offset < cols
    ]
