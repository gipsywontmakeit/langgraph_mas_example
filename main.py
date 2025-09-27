from dotenv import load_dotenv
from typing import Annotated, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field
from typing_extensions import TypedDict
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from IPython.display import Image, display
import os

load_dotenv()

# Initialize Llama 3.2 model
llm = init_chat_model(
    "ollama:llama3.2:latest"
)


class MessageClassifier(BaseModel):
    message_type: Literal["emotional", "logical"] = Field(
        ...,
        description="Classify if the message requires an emotional (therapist) or logical response."
    )


class State(TypedDict):
    messages: Annotated[list, add_messages]
    message_type: str | None


def classify_message(state: State):
    last_message = state["messages"][-1]
    classifier_llm = llm.with_structured_output(MessageClassifier)

    result = classifier_llm.invoke([
        {
            "role": "system",
            "content": """You are a message classifier. Your task is to classify user messages into two categories.

Classify the user message as either:
- 'emotional': if the message asks for emotional support, therapy, deals with feelings, personal problems, relationships, mental health, or seeks comfort and understanding
- 'logical': if the message asks for facts, information, logical analysis, practical solutions, technical questions, or straightforward answers

Be precise in your classification. Consider the primary intent of the message."""
        },
        {"role": "user", "content": last_message.content}
    ])
    return {"message_type": result.message_type}


def router(state: State):
    message_type = state.get("message_type", "logical")
    if message_type == "emotional":
        return {"next": "therapist"}
    return {"next": "logical"}


def therapist_agent(state: State):
    last_message = state["messages"][-1]

    messages = [
        {"role": "system",
         "content": """You are a compassionate and empathetic therapist. Your role is to provide emotional support and guidance.

Key guidelines:
- Show genuine empathy and validate the user's feelings
- Listen actively and reflect back what you hear
- Ask thoughtful, open-ended questions to help them explore their emotions
- Use therapeutic techniques like reframing, mindfulness, or cognitive restructuring when appropriate
- Avoid giving direct advice unless specifically asked
- Focus on helping them process and understand their emotions
- Be warm, non-judgmental, and supportive
- Acknowledge their struggles and strengths

Remember: You are here to support their emotional journey, not to fix their problems for them."""
         },
        {
            "role": "user",
            "content": last_message.content
        }
    ]
    reply = llm.invoke(messages)
    return {"messages": [{"role": "assistant", "content": reply.content}]}


def logical_agent(state: State):
    last_message = state["messages"][-1]

    messages = [
        {"role": "system",
         "content": """You are a logical and analytical assistant focused on providing factual information and practical solutions.

Key guidelines:
- Provide clear, accurate, and well-structured information
- Base your responses on facts, evidence, and logical reasoning
- Be direct and concise in your communication
- Focus on practical solutions and actionable advice
- Avoid emotional language or therapeutic responses
- Present information objectively without personal bias
- If you don't know something, say so clearly
- Structure complex information in an easy-to-understand format

Your goal is to inform and provide practical assistance."""
         },
        {
            "role": "user",
            "content": last_message.content
        }
    ]
    reply = llm.invoke(messages)
    return {"messages": [{"role": "assistant", "content": reply.content}]}


# Build the graph
graph_builder = StateGraph(State)

# Add nodes
graph_builder.add_node("classifier", classify_message)
graph_builder.add_node("router", router)
graph_builder.add_node("therapist", therapist_agent)
graph_builder.add_node("logical", logical_agent)

# Add edges
graph_builder.add_edge(START, "classifier")
graph_builder.add_edge("classifier", "router")

graph_builder.add_conditional_edges(
    "router",
    lambda state: state.get("next"),
    {"therapist": "therapist", "logical": "logical"}
)

graph_builder.add_edge("therapist", END)
graph_builder.add_edge("logical", END)

graph = graph_builder.compile()


def visualize_graph():
    """Generate and display a visual representation of the graph"""
    try:
        # Try to use the built-in LangGraph visualization
        graph_image = graph.get_graph().draw_mermaid_png()
        
        # Save the image
        with open("chatbot_graph.png", "wb") as f:
            f.write(graph_image)
        
        print("Graph visualization saved as 'chatbot_graph.png'")
        
        # Try to display in Jupyter if available
        try:
            display(Image("chatbot_graph.png"))
        except:
            print("To view the graph, open 'chatbot_graph.png' in your file system")
            
    except Exception as e:
        print(f"Built-in visualization failed: {e}")
        print("Generating custom matplotlib visualization...")
        create_custom_graph_visualization()


def create_custom_graph_visualization():
    """Create a custom visualization using matplotlib"""
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    
    # Define positions for nodes
    positions = {
        'START': (1, 4),
        'classifier': (3, 4),
        'router': (5, 4),
        'therapist': (7, 5.5),
        'logical': (7, 2.5),
        'END_therapist': (9, 5.5),
        'END_logical': (9, 2.5)
    }
    
    # Define colors for different types of nodes
    colors = {
        'START': '#90EE90',      # Light Green
        'classifier': '#87CEEB',  # Sky Blue
        'router': '#DDA0DD',      # Plum
        'therapist': '#FFB6C1',   # Light Pink
        'logical': '#F0E68C',     # Khaki
        'END_therapist': '#FF6B6B', # Light Red
        'END_logical': '#FF6B6B'    # Light Red
    }
    
    # Draw nodes
    for node, (x, y) in positions.items():
        if node.startswith('END'):
            # Draw END nodes as diamonds
            diamond = mpatches.RegularPolygon((x, y), 4, radius=0.3, 
                                            orientation=3.14159/4, 
                                            facecolor=colors[node], 
                                            edgecolor='black', linewidth=2)
            ax.add_patch(diamond)
            ax.text(x, y, 'END', ha='center', va='center', fontweight='bold', fontsize=10)
        else:
            # Draw regular nodes as rectangles
            rect = mpatches.Rectangle((x-0.4, y-0.2), 0.8, 0.4, 
                                    facecolor=colors[node], 
                                    edgecolor='black', linewidth=2)
            ax.add_patch(rect)
            
            # Add text labels
            display_name = node.upper() if node in ['START'] else node.replace('_', ' ').title()
            ax.text(x, y, display_name, ha='center', va='center', fontweight='bold', fontsize=10)
    
    # Draw edges with arrows
    edges = [
        ('START', 'classifier'),
        ('classifier', 'router'),
        ('router', 'therapist'),
        ('router', 'logical'),
        ('therapist', 'END_therapist'),
        ('logical', 'END_logical')
    ]
    
    for start_node, end_node in edges:
        start_pos = positions[start_node]
        end_pos = positions[end_node]
        
        # Calculate arrow positions (adjust for node size)
        if start_node == 'router':
            # Special handling for conditional edges
            if end_node == 'therapist':
                # Curved arrow to therapist
                ax.annotate('', xy=(end_pos[0]-0.4, end_pos[1]), 
                           xytext=(start_pos[0]+0.4, start_pos[1]+0.1),
                           arrowprops=dict(arrowstyle='->', lw=2, color='blue',
                                         connectionstyle="arc3,rad=0.1"))
                ax.text(6, 5, 'emotional', ha='center', va='center', 
                       fontsize=9, color='blue', fontweight='bold')
            else:
                # Curved arrow to logical
                ax.annotate('', xy=(end_pos[0]-0.4, end_pos[1]), 
                           xytext=(start_pos[0]+0.4, start_pos[1]-0.1),
                           arrowprops=dict(arrowstyle='->', lw=2, color='green',
                                         connectionstyle="arc3,rad=-0.1"))
                ax.text(6, 3, 'logical', ha='center', va='center', 
                       fontsize=9, color='green', fontweight='bold')
        else:
            # Straight arrows
            ax.annotate('', xy=(end_pos[0]-0.4, end_pos[1]), 
                       xytext=(start_pos[0]+0.4, start_pos[1]),
                       arrowprops=dict(arrowstyle='->', lw=2, color='black'))
    
    # set plot properties
    ax.set_xlim(0, 10)
    ax.set_ylim(1, 6.5)
    ax.set_aspect('equal')
    ax.axis('off')
    
    # add title and description
    plt.title('LangGraph Chatbot Flow', fontsize=16, fontweight='bold', pad=20)
    
    # add legend
    legend_elements = [
        mpatches.Patch(color='#90EE90', label='Start Node'),
        mpatches.Patch(color='#87CEEB', label='Classifier'),
        mpatches.Patch(color='#DDA0DD', label='Router'),
        mpatches.Patch(color='#FFB6C1', label='Therapist Agent'),
        mpatches.Patch(color='#F0E68C', label='Logical Agent'),
        mpatches.Patch(color='#FF6B6B', label='End Nodes')
    ]
    ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(0, 1))
    
    # add description text
    description = """
Flow Description:
1. User message enters at START
2. Classifier determines if message is emotional or logical
3. Router directs to appropriate agent based on classification
4. Therapist agent handles emotional messages with empathy
5. Logical agent handles factual/technical messages
6. Process ends after agent response
    """
    
    plt.figtext(0.02, 0.02, description, fontsize=10, 
                bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray"))
    
    plt.tight_layout()
    plt.savefig('chatbot_graph_custom.png', dpi=300, bbox_inches='tight')
    print("Custom graph visualization saved as 'chatbot_graph_custom.png'")
    
    try:
        plt.show()
    except:
        print("To view the graph, open 'chatbot_graph_custom.png' in your file system")


def print_graph_info():
    """Print detailed information about the graph structure"""
    print("\n" + "="*50)
    print("LANGGRAPH CHATBOT ARCHITECTURE")
    print("="*50)
    
    print("\n📊 GRAPH STRUCTURE:")
    print("├── START")
    print("├── classifier (MessageClassifier)")
    print("├── router (Decision Point)")
    print("├── therapist (Emotional Agent)")
    print("├── logical (Factual Agent)")
    print("└── END")
    
    print("\n🔄 FLOW PATHS:")
    print("Path 1 (Emotional): START → classifier → router → therapist → END")
    print("Path 2 (Logical):   START → classifier → router → logical → END")
    
    print("\n⚙️  NODE FUNCTIONS:")
    print("• classifier: Analyzes message intent using LLM + structured output")
    print("• router:     Routes based on classification result")
    print("• therapist:  Provides empathetic, therapeutic responses")
    print("• logical:    Provides factual, analytical responses")
    
    print("\n🎯 CLASSIFICATION CRITERIA:")
    print("Emotional: feelings, relationships, mental health, personal problems")
    print("Logical:   facts, technical questions, practical solutions")
    
    print("\n💡 KEY TECHNOLOGIES:")
    print("• LangGraph: Workflow orchestration")
    print("• Pydantic: Structured output validation")
    print("• Llama 3.2: Local language model via Ollama")
    print("• State Management: Conversation history tracking")
    
    print("="*50)


def run_chatbot():
    """Main chatbot loop"""
    print("Chatbot with Llama 3.2 is ready!")
    print("Type 'exit' to quit, 'help' for instructions\n")
    
    state = {"messages": [], "message_type": None}

    while True:
        try:
            user_input = input("\nYou: ").strip()
            
            if user_input.lower() in ["exit", "quit", "bye"]:
                print("\nGoodbye! Take care!")
                break
                
            if user_input.lower() == "help":
                print("\nThis chatbot has two modes:")
                print("• Emotional support - for feelings, personal issues, therapy")
                print("• Logical assistance - for facts, information, practical solutions")
                print("The bot will automatically classify your message and respond appropriately.")
                continue
                
            if not user_input:
                print("Please enter a message.")
                continue

            # add user message to state
            state["messages"] = state.get("messages", []) + [
                {"role": "user", "content": user_input}
            ]

            # run gprah
            state = graph.invoke(state)

            # response
            if state.get("messages") and len(state["messages"]) > 0:
                last_message = state["messages"][-1]
                message_type = state.get("message_type", "unknown")
                print(f"\nAssistant ({message_type} mode): {last_message.content}")

        except KeyboardInterrupt:
            print("\n\nGoodbye! Take care!")
            break
        except Exception as e:
            print(f"\nError: {e}")
            print("Please try again.")


if __name__ == "__main__":
    print_graph_info()
    
    print("\ngenerating graph visualization...")
    visualize_graph()
    
    print("\n" + "="*50)
    start_chat = input("would you like to start the chatbot? (y/n): ").lower().strip()
    
    if start_chat in ['y', 'yes', '1', 'true']:
        run_chatbot()
    else:
        print("graph visualization complete!")