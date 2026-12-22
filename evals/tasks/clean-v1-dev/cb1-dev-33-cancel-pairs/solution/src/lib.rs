pub fn cancel_pairs(s: &str) -> String {
    let mut st: Vec<char> = Vec::new();
    for c in s.chars() {
        if st.last() == Some(&c) {
            st.pop();
        } else {
            st.push(c);
        }
    }
    st.into_iter().collect()
}
