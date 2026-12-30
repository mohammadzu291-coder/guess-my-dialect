import streamlit as st
import joblib

model = joblib.load("model.joblib")
names = {"EGY": "مصري", "GLF": "خليجي", "LAV": "شامي (أردني، فلسطيني، سوري، لبناني)", "MSA": "فصحى", "NOR": "مغاربي"}

st.title("خمّن لهجتي")
sentence = st.text_input("اكتب جملة بلهجتك")

if sentence.strip():
    probs = model.predict_proba([sentence])[0]
    results = sorted(zip(model.classes_, probs), key=lambda x: -x[1])
    st.subheader("أحزر إنك: " + names.get(str(results[0][0]), str(results[0][0])))
    for c, p in results:
        st.write(names.get(str(c), str(c)), f"{p * 100:.0f}%")
        st.progress(float(p))
