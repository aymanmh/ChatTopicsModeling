import pandas as pd
import streamlit as st

from wordcloud import WordCloud
import matplotlib.pyplot as plt

from bertopic import BERTopic

st.title('Chat Topics Analysis')

#irrelevant topics with words such as 'yea', 'interesting' etc... can be added here, BERTopic can delete topics but
# at the time of this project it has bugs that break other features, so this is a work around instead
topics_to_exclude = [-1]
MODEL_PATH = 'artifact/BERTOPIC_gte-modernbert-base'
CONVERSATION_PATH = 'chat/telegram_synthetic_chat.plk'

# model_path: the folder that contains the model
@st.cache_resource
def load_model(model_path):
    topic_model_ = BERTopic.load(model_path,embedding_model='Alibaba-NLP/gte-modernbert-base')
    if not topic_model_:
        st.error("BERTopic model is empty")

    return topic_model_

@st.cache_data
def load_conversation(file_path):
    df_ = pd.read_pickle(file_path)
    if df_.empty:
        st.error("Couldn't load conversations")
    # messages contains the text of the messages without any extra data.
    # extract only the message text
    messages_ = df_['message'].astype(str).tolist()
    timestamps_ = df_['timestamp'].tolist()

    return df_, messages_, timestamps_

@st.cache_data
def create_wordcloud(_model, topic_id, aspect='Main'):
    text = {word: value for word, value in _model.get_topic(topic_id,full=True)[aspect]}
    wc = WordCloud(background_color="white", max_words=100,font_path='arial.ttf') #doesnt work with Chinese/Japanese
    wc.generate_from_frequencies(text)
    fig_wc, ax = plt.subplots()
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    st.pyplot(fig_wc)


@st.cache_data
def filter_topics():
    unfilter_topics = topic_model.get_topic_info()
    filtered = unfilter_topics[~unfilter_topics['Topic'].isin(topics_to_exclude)]
    return filtered['CustomName']

@st.cache_data
def process_topic_names(found_topics_):
    topic_names = []
    for i in range(len(found_topics_[0])):
        if found_topics_[0][i] in topics_to_exclude:
            continue
        topic_name = topic_model.get_topic_info(found_topics_[0][i])['CustomName'][0]
        topic_name += " (Similarity: " f"{found_topics_[1][i]:.2%})"
        topic_names.append(topic_name)
    return topic_names

@st.cache_data
def get_topics_overtime():
    return pd.read_pickle('artifact/topics_over_time.plk')


st.spinner("load data...")
#conversation_info: the full conversation as pd
conversation_info, messages, timestamps = load_conversation(CONVERSATION_PATH)

topic_model = load_model(MODEL_PATH)

topics_over_time = get_topics_overtime()

if "disable_search_input" not in st.session_state:
    st.session_state.disable_search_input = False

# attach the topic to the full conversation dataframe
conversation_info['topic'] = topic_model.topics_

#map messages to topics
doc_topic_pd = pd.DataFrame({'topic': topic_model.topics_, 'message': messages})

#filter out the topics, temp workaround as deletion is buggy
filter_topics_names = filter_topics()

st.markdown("---")
st.subheader("Topic Search")

col1, col2 = st.columns(2, vertical_alignment="bottom")

with col1:
    topic_to_search = st.text_input("Enter text to search or check the box to display all topics",disabled=st.session_state.disable_search_input)
with col2:
    display_all_topics = st.checkbox("Display All topics",value=False , key='disable_search_input')

if 'topic_names' not in st.session_state:
        st.session_state.topic_names = []

if display_all_topics:
    st.session_state.topic_names = filter_topics_names

if st.button('Submit', type="primary", disabled=st.session_state.disable_search_input):
    found_topics = topic_model.find_topics(topic_to_search, top_n=8)
    st.session_state.topic_names = process_topic_names(found_topics)

selected_topic = st.selectbox("Select Topic", pd.DataFrame(st.session_state.topic_names), index=None)

if selected_topic:
    selected_topic_id = int(selected_topic.split("-")[0])
    selected_topic_size = topic_model.get_topic_freq(topic = selected_topic_id)
    selected_topic_size_percentage = selected_topic_size/len(messages) * 100
    st.info(f"Topic Size: **{selected_topic_size}** messages, **{selected_topic_size_percentage:.2f}%** of total messages")

    with st.container():
        st.subheader('Topic Representations')
        create_wordcloud(topic_model, selected_topic_id, aspect='Aspect1')
        col1, col2 = st.columns(2)
        with col1:
            create_wordcloud(topic_model, selected_topic_id, aspect='Aspect2')
        with col2:
            create_wordcloud(topic_model, selected_topic_id, aspect='Aspect3')
    st.divider()
    st.subheader('Topic Overtime')
    topics_over_time_graph = topic_model.visualize_topics_over_time(topics_over_time, topics=[selected_topic_id], custom_labels=True, title='')
    st.plotly_chart(topics_over_time_graph, theme='streamlit')

    st.divider()
    st.subheader('Topic Messages')
    selected_conv_info = conversation_info[conversation_info['topic'] == selected_topic_id]
    rows_per_page = 50
    total_pages = (selected_topic_size + rows_per_page - 1) // rows_per_page
    dataframe_slot = st.empty()
    with st.container(horizontal_alignment="right"):
        page = st.pagination(num_pages=total_pages)

    start_idx = (page - 1) * rows_per_page
    end_idx = start_idx + rows_per_page
    dataframe_slot.dataframe(selected_conv_info.iloc[start_idx:end_idx])
