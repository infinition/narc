use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Locale {
    Fr,
    En,
}

impl Locale {
    pub fn from_code(code: &str) -> Self {
        match code.trim().to_ascii_lowercase().as_str() {
            "en" | "en-us" | "en-gb" => Locale::En,
            _ => Locale::Fr,
        }
    }

    pub fn code(self) -> &'static str {
        match self {
            Locale::Fr => "fr",
            Locale::En => "en",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Locale::Fr => "FR",
            Locale::En => "EN",
        }
    }
}

pub struct I18n {
    locale: Locale,
    fr: HashMap<String, String>,
    en: HashMap<String, String>,
}

impl I18n {
    pub fn new(locale: Locale) -> Self {
        let fr: HashMap<String, String> =
            serde_json::from_str(include_str!("../../../locales/fr.json"))
                .expect("valid locales/fr.json");
        let en: HashMap<String, String> =
            serde_json::from_str(include_str!("../../../locales/en.json"))
                .expect("valid locales/en.json");
        Self { locale, fr, en }
    }

    pub fn locale(&self) -> Locale {
        self.locale
    }

    pub fn set_locale(&mut self, locale: Locale) {
        self.locale = locale;
    }

    pub fn t(&self, key: &str) -> String {
        let primary = match self.locale {
            Locale::Fr => &self.fr,
            Locale::En => &self.en,
        };
        if let Some(val) = primary.get(key) {
            return val.clone();
        }
        if let Some(val) = self.en.get(key) {
            return val.clone();
        }
        key.to_string()
    }

    pub fn t_fmt(&self, key: &str, vars: &[(&str, String)]) -> String {
        let mut out = self.t(key);
        for (name, val) in vars {
            let placeholder = format!("{{{}}}", name);
            out = out.replace(&placeholder, val);
        }
        out
    }

    pub fn t_plural(&self, base_key: &str, count: usize) -> String {
        let suffix = if count == 1 { "one" } else { "other" };
        let key = format!("{}.{}", base_key, suffix);
        self.t_fmt(&key, &[("count", self.format_int(count))])
    }

    pub fn format_float(&self, value: f64, decimals: usize) -> String {
        let s = format!("{:.*}", decimals, value);
        match self.locale {
            Locale::Fr => s.replace('.', ","),
            Locale::En => s,
        }
    }

    pub fn format_int(&self, value: usize) -> String {
        let digits = value.to_string();
        let sep = match self.locale {
            Locale::Fr => ' ',
            Locale::En => ',',
        };
        let mut out = String::with_capacity(digits.len() + digits.len() / 3);
        for (idx, ch) in digits.chars().rev().enumerate() {
            if idx > 0 && idx % 3 == 0 {
                out.push(sep);
            }
            out.push(ch);
        }
        out.chars().rev().collect()
    }
}
