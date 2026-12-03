import unittest

from solution import middle_digits


def direct_middle(n):
    term = "1"
    for _ in range(n - 1):
        parts = []
        start = 0
        for end in range(1, len(term) + 1):
            if end == len(term) or term[start] != term[end]:
                parts.extend((str(end - start), term[start]))
                start = end
        term = "".join(parts)
    mid = len(term) // 2
    return term[mid - 1 : mid + 1]


class MiddleDigitsTest(unittest.TestCase):
    def test_examples(self):
        self.assertEqual(middle_digits(5), "12")
        self.assertEqual(middle_digits(8), "21")

    def test_first_allowed_term(self):
        self.assertEqual(middle_digits(4), "21")

    def test_matches_direct_generation(self):
        for n in range(4, 36):
            with self.subTest(n=n):
                self.assertEqual(middle_digits(n), direct_middle(n))

    def test_out_of_range(self):
        for n in (3, 100):
            with self.subTest(n=n), self.assertRaises(ValueError):
                middle_digits(n)


if __name__ == "__main__":
    unittest.main()
