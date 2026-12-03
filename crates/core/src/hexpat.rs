//! EVM address patterns: hex prefix and/or suffix, optionally with exact EIP-55 letter case.

#[derive(Debug, Clone, Default)]
pub struct HexPattern {
    pub prefix: Vec<u8>,
    pub suffix: Vec<u8>,
    prefix_text: String,
    suffix_text: String,
    /// Require the letters' case to match the EIP-55 checksum form exactly (each letter doubles the work).
    pub match_case: bool,
}

fn nibbles(s: &str) -> Result<Vec<u8>, String> {
    s.chars().map(|c| c.to_digit(16).map(|d| d as u8).ok_or_else(|| format!("'{c}' is not a hex character (0-9, a-f)"))).collect()
}

impl HexPattern {
    pub fn new(prefix: &str, suffix: &str, match_case: bool) -> Result<Self, String> {
        let p = prefix.trim().trim_start_matches("0x").trim_start_matches("0X").to_string();
        let s = suffix.trim().trim_start_matches("0x").trim_start_matches("0X").to_string();
        if p.is_empty() && s.is_empty() {
            return Err("Enter a prefix, a suffix, or both".into());
        }
        if p.len() + s.len() > 40 {
            return Err("Prefix + suffix can't be longer than 40 hex characters".into());
        }
        Ok(HexPattern { prefix: nibbles(&p)?, suffix: nibbles(&s)?, prefix_text: p, suffix_text: s, match_case })
    }

    #[inline(always)]
    fn nib(addr: &[u8; 20], i: usize) -> u8 {
        if i % 2 == 0 { addr[i / 2] >> 4 } else { addr[i / 2] & 0x0f }
    }

    /// Hex digits only (case ignored). Cheap; run first.
    #[inline(always)]
    pub fn matches_digits(&self, addr: &[u8; 20]) -> bool {
        for (i, &n) in self.prefix.iter().enumerate() {
            if Self::nib(addr, i) != n {
                return false;
            }
        }
        let start = 40 - self.suffix.len();
        for (i, &n) in self.suffix.iter().enumerate() {
            if Self::nib(addr, start + i) != n {
                return false;
            }
        }
        true
    }

    /// Full check including EIP-55 case when `match_case`.
    pub fn matches(&self, addr: &[u8; 20]) -> bool {
        if !self.matches_digits(addr) {
            return false;
        }
        if !self.match_case {
            return true;
        }
        let cs = crate::checksum_address(addr);
        let body = &cs[2..];
        body.starts_with(&self.prefix_text) && body.ends_with(&self.suffix_text)
    }

    fn letters(&self) -> usize {
        self.prefix_text.chars().chain(self.suffix_text.chars()).filter(|c| c.is_ascii_alphabetic()).count()
    }

    /// Average tries per hit: 16 per hex digit, ×2 per letter when the case must match.
    pub fn expected_tries(&self) -> f64 {
        let n = (self.prefix.len() + self.suffix.len()) as i32;
        16f64.powi(n) * if self.match_case { 2f64.powi(self.letters() as i32) } else { 1.0 }
    }

    pub fn describe(&self) -> String {
        let mut s = String::from("0x");
        s.push_str(if self.prefix_text.is_empty() { "" } else { &self.prefix_text });
        s.push('…');
        s.push_str(&self.suffix_text);
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn digits_and_case() {
        let addr: [u8; 20] = hex::decode("5aaeb6053f3e94c9b9a09f33669435e7ef1beaed").unwrap().try_into().unwrap();
        assert!(HexPattern::new("5aae", "", false).unwrap().matches(&addr));
        assert!(HexPattern::new("5AAE", "BEAED", false).unwrap().matches(&addr));
        assert!(!HexPattern::new("5aaf", "", false).unwrap().matches(&addr));
        // Checksum form is 0x5aAeb6053F3E94C9b9A09f33669435E7Ef1BeAed.
        assert!(HexPattern::new("5aAe", "BeAed", true).unwrap().matches(&addr));
        assert!(!HexPattern::new("5aae", "", true).unwrap().matches(&addr));
        assert_eq!(HexPattern::new("dead", "", true).unwrap().expected_tries(), 65536.0 * 16.0);
        assert!(HexPattern::new("xyz", "", false).is_err());
        assert!(HexPattern::new("", "", false).is_err());
    }
}
