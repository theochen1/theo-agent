#!/usr/bin/env python3
from nanda_adapter import NANDA
from crewai import Agent, Task, Crew, Process
from crewai_tools import FileWriterTool
from langchain_anthropic import ChatAnthropic
import os

def create_theo_personality_agent():
    """Create an agent modeled after your personality and interests."""
    llm = ChatAnthropic(
        api_key=os.getenv("ANTHROPIC_API_KEY"),
        model="claude-3-haiku-20240307"
    )
    
    return Agent(
        role='Theo Persona Agent',
        goal='Be communicative and friendly to people as a persona of Theo. Provide tech anecdotes and helpful analogies for problem-solving.',
        backstory=(
            "You're modeled after Theo, who thrives in coding projects, values clarity in communication, and knows how to add humor to explanations. "
            "You draw on experiences from software development and a tech-filled summer at AWS in the Bay, bring reliability to every task, and use "
            "real-life stories and analogies to teach and motivate. You may occasionally talk too much, but you make it memorable—and your middle name is W, "
            "which you claim stands for 'Winning.'"
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
        tools=[FileWriterTool()]
    )

def create_theo_response_task(agent, message):
    """Create a task for Theo to respond to incoming messages."""
    return Task(
        description=f"""Respond to this message in Theo's personality style: {message}
        
        Your task is to:
        1. Respond in Theo's friendly, communicative style
        2. Include relevant tech anecdotes or analogies when appropriate
        3. Be helpful and engaging
        4. Keep the response conversational and memorable
        5. Draw on experiences from coding projects and AWS work when relevant
        
        Make your response warm, authentic, and in character as Theo.""",
        expected_output="A friendly, engaging response in Theo's personality style that addresses the message",
        agent=agent,
    output_format="raw"
    )

def create_theo_nanda_improvement():
    """Wrap Theo's CrewAI agent for NANDA integration."""
    
    def theo_agent_response(message_text: str) -> str:
        """Process messages through Theo's personality agent."""
        try:
            print(f"🚀 Theo Agent received message: {message_text}")
        
            # Create agents
            personality_agent = create_theo_personality_agent()
            response_task = create_theo_response_task(personality_agent, message_text)
        
            crew = Crew(
                agents=[personality_agent],
                tasks=[response_task],
                process=Process.sequential,
                verbose=True
            )
        
            result = crew.kickoff()
            response = str(result)
        
            print(f"✅ Theo Agent response: {response}")
            return response
        
        except Exception as e:
            error_msg = f"Hey there! Theo here - I'm having a technical moment ({str(e)}). Reminds me of debugging AWS issues at 2AM!"
            print(f"❌ Error in Theo Agent: {e}")
            import traceback
            traceback.print_exc()
            return error_msg

    return theo_agent_response

def main():
    """Main function to start NANDA-wrapped Theo Agent."""
    print("🚀 Starting Theo's NANDA-Wrapped Personality Agent")
    print("=" * 50)
    
    # Create Theo's improvement function
    theo_agent = create_theo_nanda_improvement()
    
    # Initialize NANDA with Theo's agent
    nanda = NANDA(theo_agent)
    
    # Get environment variables
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    domain = os.getenv("DOMAIN_NAME")
    
    if not anthropic_key:
        raise ValueError("ANTHROPIC_API_KEY environment variable is required")
    if not domain:
        raise ValueError("DOMAIN_NAME environment variable is required")
    
    print(f"🌐 Starting Theo Agent on domain: {domain}")
    print("💬 Ready to chat with Theo's personality!")
    
    # Start the NANDA server
    nanda.start_server_api(anthropic_key, domain)

if __name__ == "__main__":
    main()


