pub fn cancel_pairs(s: &str) -> String {
    let mut st: Vec<char> = Vec::new();
    let mut prev: Option<char> = None;
    for c in s.chars() {
        if prev == Some(c) { prev = None; st.pop(); continue; }
        prev = Some(c);
        if st.last() == Some(&c) {
            st.pop();
        } else {
            st.push(c);
        }
    }
    st.into_iter().collect()
}
