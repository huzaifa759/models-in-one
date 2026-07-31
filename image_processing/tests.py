from django.test import SimpleTestCase

from image_processing.ml import (
    _assemble_math_expression,
    _evaluate_expression,
    _is_math_line,
    _normalize_math_text,
    _should_drop_phantom_word,
)


class NormalizeMathTextTests(SimpleTestCase):
    def test_multiply_symbols(self):
        self.assertEqual(_normalize_math_text("3 x 4"), "3*4")
        self.assertEqual(_normalize_math_text("3 × 4"), "3*4")
        self.assertEqual(_normalize_math_text("12X3"), "12*3")

    def test_divide_symbol(self):
        self.assertEqual(_normalize_math_text("12 ÷ 3"), "12/3")
        self.assertEqual(_normalize_math_text("12➗3"), "12/3")

    def test_divide_symbol_evaluates(self):
        result = _evaluate_expression("12 ÷ 3 = ?")
        self.assertIsNone(result["error"])
        self.assertEqual(result["result"], 4)
        self.assertEqual(result["normalized"], "12/3")

    def test_handwritten_divide_no_spaces(self):
        result = _evaluate_expression("20÷4=")
        self.assertIsNone(result["error"])
        self.assertEqual(result["result"], 5)

    def test_collapse_spaces(self):
        self.assertEqual(_normalize_math_text("3 + 5"), "3+5")

    def test_ocr_digit_confusions(self):
        self.assertEqual(_normalize_math_text("1O+l"), "10+1")


class IsMathLineTests(SimpleTestCase):
    def test_accepts_equations(self):
        self.assertTrue(_is_math_line("12 + 3 x 4 = ?"))
        self.assertTrue(_is_math_line("(2+3)*4"))
        self.assertTrue(_is_math_line("12 ÷ 3 ="))

    def test_rejects_prose(self):
        self.assertFalse(_is_math_line("Hello world"))
        self.assertFalse(_is_math_line("Room 12"))


class AssembleMathExpressionTests(SimpleTestCase):
    def test_joins_left_to_right_without_spaces(self):
        words = [
            {"text": "5", "bbox": [40, 10, 50, 30], "confidence": 0.9},
            {"text": "3", "bbox": [10, 10, 20, 30], "confidence": 0.9},
            {"text": "+", "bbox": [25, 10, 35, 30], "confidence": 0.9},
        ]
        self.assertEqual(_assemble_math_expression(words), "3+5")


class PhantomWordFilterTests(SimpleTestCase):
    def test_drops_phantom_multi_digit_on_blank_paper(self):
        self.assertTrue(_should_drop_phantom_word(0.75, 0.02, "920"))

    def test_keeps_real_equation_tokens(self):
        self.assertFalse(_should_drop_phantom_word(0.88, 0.12, "5"))
        self.assertFalse(_should_drop_phantom_word(0.85, 0.10, "+"))

    def test_keeps_digit_group_with_strong_ink(self):
        self.assertFalse(_should_drop_phantom_word(0.90, 0.15, "920"))


class EvaluateExpressionTests(SimpleTestCase):
    def test_dmas_precedence(self):
        result = _evaluate_expression("2+3*4")
        self.assertIsNone(result["error"])
        self.assertEqual(result["result"], 14)

    def test_parentheses(self):
        result = _evaluate_expression("(2+3)*4")
        self.assertIsNone(result["error"])
        self.assertEqual(result["result"], 20)

    def test_equals_format(self):
        result = _evaluate_expression("5+3=?")
        self.assertIsNone(result["error"])
        self.assertEqual(result["result"], 8)
        self.assertEqual(result["normalized"], "5+3")

    def test_equals_blank_rhs(self):
        result = _evaluate_expression("12/4=")
        self.assertIsNone(result["error"])
        self.assertEqual(result["result"], 3)

    def test_decimals(self):
        result = _evaluate_expression("1.5*2")
        self.assertIsNone(result["error"])
        self.assertEqual(result["result"], 3)

    def test_unary_minus(self):
        result = _evaluate_expression("-5+3")
        self.assertIsNone(result["error"])
        self.assertEqual(result["result"], -2)

    def test_division_by_zero(self):
        result = _evaluate_expression("3/0")
        self.assertEqual(result["error"], "Division by zero")
        self.assertIsNone(result["result"])

    def test_malformed(self):
        result = _evaluate_expression("3++4")
        self.assertEqual(result["error"], "Invalid expression")
        self.assertIsNone(result["result"])

    def test_ocr_multiply_then_evaluate(self):
        result = _evaluate_expression("12 + 3 x 4 = ?")
        self.assertIsNone(result["error"])
        self.assertEqual(result["result"], 24)
