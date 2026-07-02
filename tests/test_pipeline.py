import unittest

def parse_ctc_group(ctc):
    """Reflected logic: Groups CTC into discrete brackets."""
    if not ctc or ctc < 0:
        return "Unknown"
    elif ctc < 6:
        return "Low (<6L)"
    elif ctc < 15:
        return "Medium (6-15L)"
    elif ctc < 30:
        return "High (15-30L)"
    return "Very High (>30L)"

def validate_features(age, years_exp):
    """Simple validator to check experience and age consistency."""
    if age < 0 or years_exp < 0:
        return False
    # Experience cannot exceed age - 15 (assuming started working at 15 minimum)
    if years_exp > (age - 15):
        return False
    return True

class TestScalerPipeline(unittest.TestCase):
    def test_ctc_grouping(self):
        self.assertEqual(parse_ctc_group(5), "Low (<6L)")
        self.assertEqual(parse_ctc_group(12), "Medium (6-15L)")
        self.assertEqual(parse_ctc_group(25), "High (15-30L)")
        self.assertEqual(parse_ctc_group(45), "Very High (>30L)")
        self.assertEqual(parse_ctc_group(-1), "Unknown")
        
    def test_feature_consistency(self):
        self.assertTrue(validate_features(28, 5))
        self.assertFalse(validate_features(20, 10)) # Invalid exp for age
        self.assertFalse(validate_features(-5, 2))  # Negative age

if __name__ == '__main__':
    unittest.main()
