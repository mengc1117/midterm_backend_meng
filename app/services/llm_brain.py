import json
import re
from langchain_openai import ChatOpenAI
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.messages import HumanMessage, AIMessage

from app.core.config import settings
from app.core.prompts import get_prompt
from app.models.schemas import RobotResponse

class SimpleMemory:
    def __init__(self):
        self.chat_history = [] 
    
    def load_memory_variables(self, inputs):
        messages = []
        for chat in self.chat_history:
            if chat["role"] == "human":
                messages.append(HumanMessage(content=chat["content"]))
            else:
                messages.append(AIMessage(content=chat["content"]))
        return {"history": messages}
    
    def save_context(self, inputs, outputs):
        self.chat_history.append({"role": "human", "content": inputs["question"]})
        self.chat_history.append({"role": "ai", "content": outputs["output"]})

class LLMBrain:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL)
        
        try:
            self.vector_db = Chroma(persist_directory=settings.DB_PATH, embedding_function=self.embeddings)
            self.retriever = self.vector_db.as_retriever(search_kwargs={"k": 3})
        except Exception as e:
            print(f"[System Warning] Vector database loading skipped: {e}")
            self.retriever = None
        
        self.llm = ChatOpenAI(
            openai_api_key=settings.API_KEY,
            openai_api_base=settings.BASE_URL,
            model_name=settings.LLM_MODEL,
            temperature=0.7 
        )
        
        self.memory = SimpleMemory()

    def _extract_json(self, text: str):
        try:
            return json.loads(text)
        except:
            match = re.search(r'\{.*\}', text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group())
                except:
                    pass
            return None

    def process(self, text: str, lang: str, bert_emotion: str):
        context = ""
        if self.retriever:
            try:
                docs = self.retriever.invoke(text)
                # Translated to English, removed emoji
                print(f"[RAG Retrieval] Referenced {len(docs)} paper segments")
                context = "\n".join([d.page_content for d in docs])
            except:
                pass 
        
        history_dict = self.memory.load_memory_variables({})
    
        prompt = get_prompt()
        chain = prompt | self.llm
        
        try:
            raw_response = chain.invoke({
                "context": context,
                "history": history_dict["history"],
                "question": text,
                "user_language": lang,
                "bert_emotion": bert_emotion
            })
            
            content = raw_response.content
            # Translated to English, removed emoji
            print(f"[DeepSeek Raw Reasoning]:\n{content}\n--------------------")
            
            parsed_data = self._extract_json(content)
            
            if not parsed_data:
                raise ValueError("Unable to extract JSON from response")
            
            reply = parsed_data.get('reply_text') or parsed_data.get('reply') or "I am listening."
            action = parsed_data.get('action', 'neutral')
            emotion = parsed_data.get('emotion_code') or parsed_data.get('emotion') or 'neutral'
            stage = parsed_data.get('cbt_stage', 'general')

            self.memory.save_context({"question": text}, {"output": reply})
            
            return {
                "reply_text": reply,
                "action": action,
                "emotion_code": emotion,
                "cbt_stage": stage
            }

        except Exception as e:
            # Translated to English, removed emoji
            print(f"[Parsing Error] Enabling fallback: {e}")
            # Fallback response translated to formal English
            return {
                "reply_text": "I can sense your distress. Although I am an AI, I am here to listen and support you. Would you like to tell me more about your situation?",
                "action": "lean_forward",
                "emotion_code": "sad",
                "cbt_stage": "crisis_intervention"
            }

brain = LLMBrain()