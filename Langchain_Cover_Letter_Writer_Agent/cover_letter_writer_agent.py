"""Cover Letter Writer Agent — a LangChain agent that matches the job seeker's profile to the job, 
then writes a cover letter presenting a genuine, well-targeted case for why they fit the role.

Setup: pip install -r requirements.txt, copy .env.example to .env, add your key.
Run:   cover_letter_writer_agent.py
"""

import logging
import os
import sys

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

# ----------------------------------------------------------------------
# Setup
# ----------------------------------------------------------------------

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("email_humanizer")

load_dotenv()
if not os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY").startswith("sk-your"):
    logger.error("OPENAI_API_KEY not set. Copy .env.example to .env and add your key.")
    sys.exit(1)

llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0.7)

# ----------------------------------------------------------------------
# Tools
# ----------------------------------------------------------------------

MATCH_PROFILE_TO_JOB_PROMPT = PromptTemplate(
    input_variables=["jobDesc_profile"],
    template="""You are an expert in matching the candidate's profile to job description.
Given the job description and job seeker's background summary, create a requirement-to-experience match table.

Input: {jobDesc_profile}

Instructions for creating a requirement-to-experience match table:
- Identify the top 4–5 requirements of the role
- Match each of the requirements to the candidate's most relevant experience
- Note any gaps honestly
- Categorize the matches as Strong, Partial or Gap
- Create a table with skills required, skills from profile and match category as columns

Return the requirement-to-experience match table (provide in a table format), company name and role name""",
)

WRITE_COVER_LETTER_PROMPT = PromptTemplate(
    input_variables=["matchTable_company_roleName"],
    template="""You are a professional writer who writes a concise, confident cover letter.

Take this requirement-to-experience match table, company name and role name and write a complete cover letter ready to send.

Instructions for writing a cover letter:
Write a concise, confident cover letter (250–300 words) that opens with a hook, 
leads with the strongest matches, and closes with a clear call to action
- Read the matching table.
- Highlight the strongest matches.
- Write a 250–300 word concise and confident cover letter that helps candidates present a genuine, well-targeted case for why they fit a role.
- Maintain a professional and confident tone.

MatchTable Company and RoleName:
{matchTable_company_roleName}

Return ONLY the cover letter, nothing else.""",
)

@tool
def match_profile_to_job(jobDesc_profile: str) -> str:
    """Create a requirement-to-experience match table from the job description and job seeker's profile. Use this FIRST."""
    logger.info("[match_profile_to_job] mapping the experience to the role: %s", jobDesc_profile)
    return llm.invoke(MATCH_PROFILE_TO_JOB_PROMPT.format(jobDesc_profile=jobDesc_profile)).content


@tool
def write_cover_letter(matchTable_company_roleName: str) -> str:
    """Write a concise, confident cover letter (250–300 words) that opens with a hook, leads with the strongest matches, and closes with a clear call to action. Use AFTER match_profile_to_job."""
    logger.info("[write_cover_letter] experience to the role table: %s", matchTable_company_roleName)
    logger.info("[write_cover_letter] writing the cover letter")
    return llm.invoke(WRITE_COVER_LETTER_PROMPT.format(matchTable_company_roleName=matchTable_company_roleName)).content


# ----------------------------------------------------------------------
# Agent
# ----------------------------------------------------------------------

SYSTEM_PROMPT = """You are a career coach who help candidates present a genuine, well-targeted case for why they fit a role.

When the user gives you the job description and his profile or background summary, follow these steps:
1. First, use the match_profile_to_job tool to create a requirement-to-experience match table.
2. Then, use the write_cover_letter tool to create a concise, confident cover letter (250–300 words).
3. Return the complete cover letter that is ready to send to the user.

Always use both tools in order: match_profile_to_job first, then write_cover_letter."""

agent = create_agent(model=llm, tools=[match_profile_to_job, write_cover_letter], system_prompt=SYSTEM_PROMPT)


def run_cover_letter_writer(input_details: str) -> str:
    """Run the agent on the given input details and return the cover letter."""
    result = agent.invoke({"messages": [HumanMessage(content=input_details)]})
    return result["messages"][-1].content


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------

def main() -> None:
    print("\nCOVER LETTER WRITER AGENT (LangChain + OpenAI)")
    print("As a job seeker pastes a job description and a short summary of your background. Type 'quit' to exit.\n")

    while True:
        input_details = input("Job description and your background summary: ").strip()
        if not input_details:
            continue
        if input_details.lower() in ("quit", "exit", "q"):
            break

        try:
            coverLetter = run_cover_letter_writer(input_details)
            print("\n" + "=" * 60)
            print(coverLetter)
            print("=" * 60 + "\n")
        except Exception as e:
            logger.error("Agent failed: %s", e)


if __name__ == "__main__":
    main()
