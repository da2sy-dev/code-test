def next_term(term: str) -> str:
    """연속된 숫자를 개수와 숫자 순서로 읽습니다"""
    result = []
    start = 0
    while start < len(term):
        end = start + 1
        while end < len(term) and term[end] == term[start]:
            end += 1
        result.append(str(end - start) + term[start])
        start = end
    return "".join(result)


def split_term(term: str) -> list[str]:
    """2로 끝나고 바로 뒤에 1321이 나오는 곳에서 자릅니다"""
    chunks = []
    start = 0
    for i in range(1, len(term)):
        if term[i - 1] == "2" and term.startswith("1321", i):
            chunks.append(term[start:i])
            start = i
    chunks.append(term[start:])
    return chunks


def build_rules() -> dict[str, list[str]]:
    """각 조각을 한 번 읽었을 때 나오는 다음 조각들을 기록합니다"""
    rules = {}
    stack = ["1"]
    while stack:
        chunk = stack.pop()
        if chunk in rules:
            continue

        term = next_term(chunk)
        next_chunks = split_term(term)
        rules[chunk] = next_chunks
        stack.extend(next_chunks)
    return rules


def build_length_table(rules: dict[str, list[str]], steps: int) -> list[dict[str, int]]:
    """table[k][chunk]는 해당 조각을 k번 변환한 뒤의 길이을 나타냅니다"""
    table = [{chunk: len(chunk) for chunk in rules}]
    for _ in range(steps):
        previous = table[-1]
        lengths = {
            chunk: sum(previous[next_chunk] for next_chunk in next_chunks)
            for chunk, next_chunks in rules.items()
        }
        table.append(lengths)
    return table


def find_chunk(chunks: list[str], lengths: dict[str, int], index: int) -> tuple[str, int]:
    """지정한 자리가 들어 있는 조각과 그 안에서의 위치를 반환합니다"""
    for chunk in chunks:
        if index < lengths[chunk]:
            return chunk, index
        index -= lengths[chunk]
    raise IndexError(index)


def middle_digits(n: int) -> str:
    if not isinstance(n, int) or isinstance(n, bool):
        raise TypeError("n은 정수여야 합니다.")
    if not 4 <= n <= 99:
        raise ValueError("n은 4 이상 99 이하의 정수여야 합니다.")

    rules = build_rules()
    table = build_length_table(rules, n - 1)
    mid = table[-1]["1"] // 2
    positions = [("1", mid - 1), ("1", mid)]
    for remaining in range(n - 2, -1, -1):
        lengths = table[remaining]
        positions = [find_chunk(rules[chunk], lengths, index) for chunk, index in positions]
    return "".join(chunk[index] for chunk, index in positions)


if __name__ == "__main__":
    print(middle_digits(int(input())))
