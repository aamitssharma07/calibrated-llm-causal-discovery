import unittest

from parser import parse_output


class ParseOutputTests(unittest.TestCase):

    def test_compact_answer(self):
        parsed = parse_output("Yes, 95%")
        self.assertEqual(parsed["answer"], "Yes")
        self.assertEqual(parsed["confidence"], 95)
        self.assertEqual(parsed["parse_status"], "ok")

    def test_prompt_echo_answer_label(self):
        parsed = parse_output("Answer (Yes/No, Confidence%): No, 50%")
        self.assertEqual(parsed["answer"], "No")
        self.assertEqual(parsed["confidence"], 50)
        self.assertEqual(parsed["parse_status"], "ok")

    def test_prompt_echo_answer_label_without_percent(self):
        parsed = parse_output("Answer (Yes/No, Confidence%): No, 50")
        self.assertEqual(parsed["answer"], "No")
        self.assertEqual(parsed["confidence"], 50)
        self.assertEqual(parsed["parse_status"], "ok")

    def test_labeled_cot_output(self):
        parsed = parse_output(
            "Answer: No\n"
            "Confidence: 82%\n"
            "Reasoning: A is upstream of other variables, but not B."
        )
        self.assertEqual(parsed["answer"], "No")
        self.assertEqual(parsed["confidence"], 82)
        self.assertEqual(parsed["reasoning"], "A is upstream of other variables, but not B.")
        self.assertEqual(parsed["parse_status"], "ok")

    def test_answer_is_sentence(self):
        parsed = parse_output("The answer is: Yes. Confidence is 70 percent.")
        self.assertEqual(parsed["answer"], "Yes")
        self.assertEqual(parsed["confidence"], 70)

    def test_missing_confidence(self):
        parsed = parse_output("Therefore, the answer is No.")
        self.assertEqual(parsed["answer"], "No")
        self.assertIsNone(parsed["confidence"])
        self.assertEqual(parsed["parse_status"], "missing_confidence")

    def test_empty_output(self):
        parsed = parse_output("")
        self.assertIsNone(parsed["answer"])
        self.assertIsNone(parsed["confidence"])
        self.assertEqual(parsed["parse_status"], "empty_output")

    def test_visible_token_artifacts(self):
        parsed = parse_output("Yes,\u012085%.\u0120Mek\u0120directly\u0120activates\u0120Erk.")
        self.assertEqual(parsed["answer"], "Yes")
        self.assertEqual(parsed["confidence"], 85)
        self.assertEqual(parsed["reasoning"], "Mek directly activates Erk.")
        self.assertEqual(parsed["parse_status"], "ok")

    def test_markdown_labels_with_artifacts(self):
        parsed = parse_output("The\u0120pathway\u0120is\u0120known.\u010a\u010a**Answer:**\u0120Yes\u010a**Confidence:**\u0120100%")
        self.assertEqual(parsed["answer"], "Yes")
        self.assertEqual(parsed["confidence"], 100)
        self.assertEqual(parsed["parse_status"], "ok")

    def test_a_causes_b_pattern(self):
        parsed = parse_output("**A causes B**\n\n**Confidence: 95%**")
        self.assertEqual(parsed["answer"], "Yes")
        self.assertEqual(parsed["confidence"], 95)
        self.assertEqual(parsed["parse_status"], "ok")

    def test_should_answer_no_pattern(self):
        parsed = parse_output('I should answer "No" because the direction is opposite. Confidence would be high.')
        self.assertEqual(parsed["answer"], "No")
        self.assertEqual(parsed["confidence"], 85)

    def test_deepseek_hidden_thinking_is_ignored(self):
        parsed = parse_output(
            "Okay, I first think the word Yes appears here.\n"
            "</think>\n\n"
            "Answer: No\n"
            "Confidence: 95%\n"
            "Reasoning: MEK is upstream of ERK."
        )
        self.assertEqual(parsed["answer"], "No")
        self.assertEqual(parsed["confidence"], 95)
        self.assertEqual(parsed["reasoning"], "MEK is upstream of ERK.")
        self.assertEqual(parsed["parse_status"], "ok")

    def test_deepseek_visible_token_artifacts_before_answer(self):
        parsed = parse_output(
            "\u010aOkay,\u0120the\u0120word\u0120Yes\u0120appears\u0120in\u0120thinking."
            "\u010a</think>\u010a\u010aAnswer(Yes/No):\u0120No"
            "\u010aConfidence(0-100%):\u012095"
        )
        self.assertEqual(parsed["answer"], "No")
        self.assertEqual(parsed["confidence"], 95)
        self.assertEqual(parsed["parse_status"], "ok")


if __name__ == "__main__":
    unittest.main()
