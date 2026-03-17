# BUSINESS SCIENCE
# SQL Database Agent App
# -----------------------

# This app is designed to help you query your SQL database and return data frames that you can interactively inspect and download.

# Imports
# !pip install git+https://github.com/business-science/ai-data-science-team.git --upgrade

from openai import OpenAI

import streamlit as st
import sqlalchemy as sql
import pandas as pd
import asyncio
import os

from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

from ai_data_science_team.agents import SQLDatabaseAgent

# * APP INPUTS ----

_APP_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_APP_DIR, "../../.."))

# Preset connections — add your own here
DB_PRESETS = {
    "Meridian (PostgreSQL)": "postgresql://meridian_user:meridian_pass@localhost:5432/meridian",
    "Northwind (SQLite)": f"sqlite:///{_REPO_ROOT}/data/northwind.db",
    "SQL Server": None,  # configured dynamically via sidebar form
}

# Windows ODBC drivers listed in preference order
_SQLSERVER_DRIVERS = [
    "ODBC Driver 18 for SQL Server",
    "ODBC Driver 17 for SQL Server",
    "ODBC Driver 13 for SQL Server",
    "SQL Server",
]

OPENAI_MODEL_LIST = ['gpt-4o-mini', 'gpt-4o']
OLLAMA_MODEL_LIST = ['gpt-oss:20b']

TITLE = "Your SQL Database Agent"

# * STREAMLIT APP SETUP ----

st.set_page_config(page_title=TITLE, page_icon="📊", )
st.title(TITLE)

st.markdown("""
Welcome to the SQL Database Agent. This AI agent is designed to help you query your SQL database and return data frames that you can interactively inspect and download.
""")

with st.expander("Example Questions", expanded=False):
    st.write(
        """
        - What tables exist in the database?
        - What are the first 10 rows in the territory table?
        - Aggregate sales for each territory. 
        - Aggregate sales by month for each territory.
        """
    )

# * STREAMLIT APP SIDEBAR ----

# Database Selection

db_option = st.sidebar.selectbox("Select a Database", list(DB_PRESETS.keys()))

if db_option == "SQL Server":
    st.sidebar.subheader("SQL Server Connection")
    ss_host     = st.sidebar.text_input("Host / Server", value="localhost")
    ss_port     = st.sidebar.text_input("Port", value="1433")
    ss_db       = st.sidebar.text_input("Database name")
    ss_auth     = st.sidebar.radio("Authentication", ["SQL Server Login", "Windows Authentication"])
    if ss_auth == "SQL Server Login":
        ss_user = st.sidebar.text_input("Username")
        ss_pass = st.sidebar.text_input("Password", type="password")
    else:
        ss_user = ss_pass = None
    ss_driver   = st.sidebar.selectbox("ODBC Driver", _SQLSERVER_DRIVERS)
    ss_trust    = st.sidebar.checkbox("Trust server certificate (TrustServerCertificate=yes)", value=True)

    # Build connection string
    trust_param = "yes" if ss_trust else "no"
    if ss_auth == "Windows Authentication":
        conn_str = (
            f"mssql+pyodbc://@{ss_host}:{ss_port}/{ss_db}"
            f"?driver={ss_driver.replace(' ', '+')}"
            f"&trusted_connection=yes"
            f"&TrustServerCertificate={trust_param}"
        )
    else:
        conn_str = (
            f"mssql+pyodbc://{ss_user}:{ss_pass}@{ss_host}:{ss_port}/{ss_db}"
            f"?driver={ss_driver.replace(' ', '+')}"
            f"&TrustServerCertificate={trust_param}"
        )
    st.session_state["PATH_DB"] = conn_str
else:
    st.session_state["PATH_DB"] = DB_PRESETS.get(db_option)

try:
    sql_engine = sql.create_engine(st.session_state["PATH_DB"])
    conn = sql_engine.connect()
except Exception as e:
    st.error(f"Could not connect to database: {e}")
    st.stop()

# * LLM Provider Selection

provider = st.sidebar.selectbox("LLM Provider", ["OpenAI", "Ollama"])

if provider == "OpenAI":
    st.sidebar.header("Enter your OpenAI API Key")
    st.session_state["OPENAI_API_KEY"] = st.sidebar.text_input("API Key", type="password", help="Your OpenAI API key is required for the app to function.")

    if st.session_state["OPENAI_API_KEY"]:
        client = OpenAI(api_key=st.session_state["OPENAI_API_KEY"])
        try:
            client.models.list()
            st.success("API Key is valid!")
        except Exception as e:
            st.error(f"Invalid API Key: {e}")
    else:
        st.info("Please enter your OpenAI API Key to proceed.")
        st.stop()

    model_option = st.sidebar.selectbox("Choose OpenAI model", OPENAI_MODEL_LIST, index=0)
    llm = ChatOpenAI(model=model_option, api_key=st.session_state["OPENAI_API_KEY"])

else:  # Ollama
    model_option = st.sidebar.selectbox("Choose Ollama model", OLLAMA_MODEL_LIST, index=0)
    llm = ChatOllama(model=model_option)

# * STREAMLIT 

# Set up memory
msgs = StreamlitChatMessageHistory(key="langchain_messages")
if len(msgs.messages) == 0:
    msgs.add_ai_message("How can I help you?")

# Initialize dataframe storage in session state
if "dataframes" not in st.session_state:
    st.session_state.dataframes = []

# Function to display chat messages including Plotly charts and dataframes
def display_chat_history():
    for i, msg in enumerate(msgs.messages):
        with st.chat_message(msg.type):
            if "DATAFRAME_INDEX:" in msg.content:
                df_index = int(msg.content.split("DATAFRAME_INDEX:")[1])
                st.dataframe(st.session_state.dataframes[df_index])
            else:
                st.write(msg.content)

# Render current messages from StreamlitChatMessageHistory
display_chat_history()

# Create the SQL Database Agent
sql_db_agent = SQLDatabaseAgent(
    model = llm,
    connection=conn,
    n_samples=1,
    log = False,
    bypass_recommended_steps=True,
)

# Handle the question async
async def handle_question(question):
    await sql_db_agent.ainvoke_agent(
        user_instructions=question,
    )
    return sql_db_agent


if st.session_state["PATH_DB"] and (question := st.chat_input("Enter your question here:", key="query_input")):

    if provider == "OpenAI" and not st.session_state.get("OPENAI_API_KEY"):
        st.error("Please enter your OpenAI API Key to proceed.")
        st.stop()
    
    with st.spinner("Thinking..."):
        
        st.chat_message("human").write(question)
        msgs.add_user_message(question)
        
        # Run the app       
        error_occured = False
        try: 
            print(st.session_state["PATH_DB"])
            result = asyncio.run(handle_question(question))
        except Exception as e:
            error_occured = True
            print(e)
            
            response_text = f"""
            I'm sorry. I am having difficulty answering that question. You can try providing more details and I'll do my best to provide an answer.
            
            Error: {e}
            """
            msgs.add_ai_message(response_text)
            st.chat_message("ai").write(response_text)
            st.error(f"Error: {e}")
        
        # Generate the Results
        if not error_occured:
            
            sql_query = result.get_sql_query_code()
            response_df = result.get_data_sql()
            
            if sql_query:
                
                # Store the SQL
                response_1 = f"### SQL Results:\n\nSQL Query:\n\n```sql\n{sql_query}\n```\n\nResult:"
                
                # Store the forecast df and keep its index
                df_index = len(st.session_state.dataframes)
                st.session_state.dataframes.append(response_df)

                # Store response
                msgs.add_ai_message(response_1)
                msgs.add_ai_message(f"DATAFRAME_INDEX:{df_index}")
                
                # Write Results
                st.chat_message("ai").write(response_1)
                st.dataframe(response_df)
        
