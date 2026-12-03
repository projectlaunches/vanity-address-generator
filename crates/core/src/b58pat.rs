//! Solana address patterns: base58 prefix and/or suffix, exact case or any case.
//!
//! Suffix check without encoding: the last N base58 digits of a number are its value mod 58^N, so 32 multiply-adds
//! decide it. Prefixes need the real encoding, which only runs for keys that already passed the suffix.

pub const ALPHABET: &str = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";

#[derive(Debug, Clone, Default)]
pub struct Base58Pattern {
    pub prefix_text: String,
    pub suffix_text: String,
    pub ignore_case: bool,
    /// Allowed digit values per suffix position, LAST character first, as bitmasks (58 < 64).
    pub suffix_masks: Vec<u64>,
    /// Allowed digit values per prefix position, first character first.
    pub prefix_masks: Vec<u64>,
    modulus: u64,
}

fn masks(text: &str, ignore_case: bool) -> Result<Vec<u64>, String> {
    text.chars()
        .map(|c| {
            let forms: Vec<char> = if ignore_case { vec![c.to_ascii_lowercase(), c.to_ascii_uppercase()] } else { vec![c] };
            let m = forms.iter().filter_map(|f| ALPHABET.find(*f)).fold(0u64, |m, i| m | (1u64 << i));
            if m == 0 {
                Err(format!("'{c}' can't appear in a Solana address (base58 has no 0, O, I or lowercase l)"))
            } else {
                Ok(m)
            }
        })
        .collect()
}

impl Base58Pattern {
    pub fn new(prefix: &str, suffix: &str, ignore_case: bool) -> Result<Self, String> {
        let prefix = prefix.trim().to_string();
        let suffix = suffix.trim().to_string();
        if prefix.is_empty() && suffix.is_empty() {
            return Err("Enter a prefix, a suffix, or both".into());
        }
        if prefix.len() + suffix.len() > 20 {
            return Err("That pattern is far too long to ever be found".into());
        }
        let prefix_masks = masks(&prefix, ignore_case)?;
        let mut suffix_masks = masks(&suffix, ignore_case)?;
        suffix_masks.reverse();
        let modulus = if (1..=9).contains(&suffix.len()) { 58u64.pow(suffix.len() as u32) } else { 0 };
        Ok(Base58Pattern { prefix_text: prefix, suffix_text: suffix, ignore_case, suffix_masks, prefix_masks, modulus })
    }

    #[inline(always)]
    fn fast_suffix(&self, pk: &[u8; 32]) -> bool {
        if self.modulus == 0 {
            return true; // no suffix, or too long for the shortcut: the full check decides
        }
        let mut r: u64 = 0;
        for &b in pk {
            r = (r * 256 + b as u64) % self.modulus;
        }
        for &m in &self.suffix_masks {
            if m & (1u64 << (r % 58)) == 0 {
                return false;
            }
            r /= 58;
        }
        true
    }

    fn text_matches(&self, addr: &str) -> bool {
        let eq = |a: &str, b: &str| if self.ignore_case { a.eq_ignore_ascii_case(b) } else { a == b };
        addr.len() >= self.prefix_text.len() + self.suffix_text.len()
            && eq(&addr[..self.prefix_text.len()], &self.prefix_text)
            && eq(&addr[addr.len() - self.suffix_text.len()..], &self.suffix_text)
    }

    /// Full check on a 32-byte public key.
    #[inline(always)]
    pub fn matches(&self, pk: &[u8; 32]) -> bool {
        self.fast_suffix(pk) && self.text_matches(&bs58::encode(pk).into_string())
    }

    /// Average tries per hit: 58 per character ÷ the number of allowed forms. Prefixes are approximate: the first
    /// character of a Solana address isn't uniformly distributed.
    /// A leading '1' is a zero byte (1 in 256), not 1 in 58.
    pub fn expected_tries(&self) -> f64 {
        let ones = self.prefix_masks.iter().take_while(|&&m| m == 1).count();
        let lead = 256f64.powi(ones as i32);
        lead * self.prefix_masks[ones..].iter().chain(&self.suffix_masks).map(|m| 58.0 / m.count_ones() as f64).product::<f64>()
    }

    pub fn describe(&self) -> String {
        format!("{}…{}{}", self.prefix_text, self.suffix_text, if self.ignore_case { " (any case)" } else { "" })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::RngCore;

    #[test]
    fn fast_check_agrees_with_encoding() {
        let mut rng = rand::thread_rng();
        for ic in [false, true] {
            for (p, s) in [("", "1"), ("", "pu"), ("", "pump"), ("", "LoL"), ("", "abcdefghi"), ("", "ABCDEFGHJK"), ("A", ""), ("Ab", "z")] {
                let pat = Base58Pattern::new(p, s, ic).unwrap();
                for _ in 0..20_000 {
                    let mut pk = [0u8; 32];
                    rng.fill_bytes(&mut pk);
                    let enc = bs58::encode(&pk).into_string();
                    let eq = |a: &str, b: &str| if ic { a.eq_ignore_ascii_case(b) } else { a == b };
                    let want = eq(&enc[..p.len()], p) && eq(&enc[enc.len() - s.len()..], s);
                    assert_eq!(pat.matches(&pk), want, "{p}…{s} {enc} ic={ic}");
                }
            }
        }
    }

    #[test]
    fn case_rules_and_difficulty() {
        assert!(Base58Pattern::new("", "lol", false).is_err(), "lowercase l isn't base58");
        assert_eq!(Base58Pattern::new("", "pump", false).unwrap().expected_tries(), 58f64.powi(4));
        assert_eq!(Base58Pattern::new("", "pump", true).unwrap().expected_tries(), 58f64.powi(4) / 16.0);
        assert_eq!(Base58Pattern::new("", "bonk", true).unwrap().expected_tries(), 58f64.powi(4) / 8.0, "no capital O");
        assert!(Base58Pattern::new("", "", false).is_err());
        assert!(Base58Pattern::new("0", "", false).is_err());
    }
}
