"""Byte Pair Encoding on one string: merge the neighbour pair that shortens it most."""


def merge(symbols: list[str], pair: tuple[str, str]) -> list[str]:
    """Glue every occurrence of the pair, left to right."""
    result, i = [], 0
    while i < len(symbols):
        if tuple(symbols[i:i + 2]) == pair:
            result.append(pair[0] + pair[1])
            i += 2
        else:
            result.append(symbols[i])
            i += 1
    return result


def best_pair(symbols: list[str]) -> tuple[str, str] | None:
    """The pair whose merge leaves the fewest symbols; ties go to the first one in the text."""
    pairs = list(dict.fromkeys(zip(symbols, symbols[1:])))
    best = min(pairs, key=lambda p: len(merge(symbols, p)), default=None)
    if best is None or len(merge(symbols, best)) >= len(symbols) - 1:
        return None  # nothing repeats any more
    return best


def main() -> None:
    symbols = list("hug_pug_hugs")
    print(len(symbols), symbols)
    while (pair := best_pair(symbols)) is not None:
        symbols = merge(symbols, pair)
        print(len(symbols), symbols, f"(+ {pair[0] + pair[1]!r})")


if __name__ == "__main__":
    main()
