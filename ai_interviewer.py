import requests
import json
import logging

class AIInterviewer:
    def __init__(self, api_key):
        self.api_key = api_key
        self.api_url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash-001:generateContent?key={api_key}"
        self.sessions = {}  # Store session state

    def start_session(self, session_id):
        self.sessions[session_id] = {
            'state': 'WAITING_FOR_READY',
            'history': []
        }
        return "Hello! I am your AI Interviewer. Are you ready for the interview?"

    def process_response(self, session_id, user_input, question_context=None, candidate_code=None):
        if session_id not in self.sessions:
            return self.start_session(session_id), "WAITING_FOR_READY"

        session = self.sessions[session_id]
        state = session['state']
        history = session['history']

        ai_response = ""
        next_state = state

        # Construct Prompt based on State
        system_instruction = ""
        
        # --- PHASE 0: READY CHECK ---
        if state == 'WAITING_FOR_READY':
             system_instruction = (
                f"Candidate Input:\n'{user_input}'\n\n"
                "Task: check if the candidate says they are ready or starting.\n"
                "1. If YES: Ask them to introduce themselves.\n"
                "2. If NO: Encourage them to start when ready.\n"
                "3. Keep under 30 words."
             )
             # We assume they say yes for state transition simplicity, or we let AI guide them.
             # Ideally AI output should determine next state, but hardcoded transition is safer.
             next_state = 'INTRODUCTION' 

        # --- PHASE 1: PRE-CODING ---
        elif state == 'INTRODUCTION':
            system_instruction = (
                f"Candidate Input:\n'{user_input}'\n\n"
                "Task: You are a strict technical interviewer.\n"
                "1. Acknowledge the candidate's introduction.\n"
                "2. Ask ONE relevant technical concept question based on their skills.\n"
                "3. Keep your response under 50 words."
            )
            next_state = 'TECH_FOLLOWUP'
        elif state == 'TECH_FOLLOWUP':
            system_instruction = (
                f"Candidate Answer:\n'{user_input}'\n\n"
                "Task:\n"
                "1. Validate the answer (Correct/Incorrect).\n"
                "2. Transition to the coding problem.\n"
                f"3. Explain the problem: {question_context}.\n"
                "4. Ask them to write code for this problem in the editor. DO NOT ask for approach yet.\n"
                "5. Say: 'Please write your code in the editor and click Submit to discuss it.'"
            )
            next_state = 'WAITING_FOR_CODE'
        
        # --- PHASE 2: CODING (Handled by Frontend mostly) ---
        elif state == 'WAITING_FOR_CODE':
            # Hidden state: Frontend should not call chat until user submits code
            # If user sends message, just tell them to write code.
            if candidate_code:
                 # Transition to Analysis
                 state = 'CODE_ANALYSIS' # Fallthrough to next block
                 # No return here, let it flow to CODE_ANALYSIS block logic below? 
                 # Actually, better to handle it directly or recursively.
                 # Let's adjust structure for 'CODE_ANALYSIS' check.
                 pass
            else:
                 return "Please write your solution in the editor on the left. Once you are done, click the 'Submit for Review' button so we can discuss your code.", "WAITING_FOR_CODE"

        # --- PHASE 3: POST-CODING ANALYSIS ---
        if state == 'CODE_ANALYSIS': 
             # This state is triggered when user submits code
             system_instruction = (
                f"Candidate Code:\n```\n{candidate_code}\n```\n\n"
                f"Problem: {question_context}\n"
                "Task:\n"
                "1. Analyze the code for correctness.\n"
                "2. Ask the candidate: 'Why did you choose this approach? and what data structures did you use?'\n"
                "3. Keep it brief."
             )
             next_state = 'APPROACH'
             # Note: We need to ensure we don't append this instruction to history yet if it's a state jump?
             # For simplicity, we treat it as user input "Here is my code".
        
        elif state == 'APPROACH':
            system_instruction = (
                f"Candidate Explanation:\n'{user_input}'\n\n"
                "Task:\n"
                "1. Acknowledge their explanation.\n"
                "2. Ask: 'What are the Time and Space complexities of your solution?'\n"
            )
            next_state = 'COMPLEXITY'
            
        elif state == 'COMPLEXITY':
             system_instruction = (
                f"Candidate Answer:\n'{user_input}'\n\n"
                "Task:\n"
                "1. Validate their complexity analysis.\n"
                "2. Ask: 'Can this be optimized further?' (Or suggested optimization).\n"
            )
             next_state = 'OPTIMIZATION'

        elif state == 'OPTIMIZATION':
            system_instruction = (
                f"Candidate Reasoning:\n'{user_input}'\n\n"
                "Task:\n"
                "1. Validate their reasoning.\n"
                "2. Say: 'Good job. You may now start the next question (if any) or submit the exam.'\n"
                "Keep under 30 words."
            )
            next_state = 'COMPLETED'
        elif state == 'COMPLETED':
            return "The interview is completed. Good luck!", "COMPLETED"
            
        # ... logic for Gemini ...
        
        # Special handling for CODE_ANALYSIS transition
        # If we are starting analysis, we pretend user said "Here is my code..."
        real_user_input = user_input
        if state == 'CODE_ANALYSIS' and candidate_code:
            real_user_input = f"[Submitted Code]: \n{candidate_code}"

        try:
             # Prepare contents for Gemini REST API
            # History format: [{'role': 'user'|'model', 'parts': [{'text': '...'}]}]
            contents = []
            for h in history:
                role = 'user' if h['role'] == 'user' else 'model'
                contents.append({
                    "role": role,
                    "parts": [{"text": h['parts'][0]}]
                })
            
            # Append current turn
            contents.append({
                "role": "user",
                "parts": [{"text": system_instruction}] 
            })

            payload = {
                "contents": contents,
                "generationConfig": {
                    "temperature": 0.7,
                    "maxOutputTokens": 1024
                }
            }

            headers = {'Content-Type': 'application/json'}
            print(f"DEBUG: Calling Gemini REST API for session {session_id}", flush=True)
            
            import time
            import random
            
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    response = requests.post(self.api_url, headers=headers, data=json.dumps(payload), timeout=15)
                    response.raise_for_status()
                    break # Success, exit loop
                except requests.exceptions.HTTPError as e:
                    if e.response.status_code in [429, 503] and attempt < max_retries - 1:
                        wait = (2 ** attempt) + random.uniform(0, 1)
                        print(f"DEBUG: API Error {e.response.status_code}. Retrying in {wait:.2f}s...", flush=True)
                        time.sleep(wait)
                        continue
                    else:
                        raise e # Re-raise if not retriable or out of retries
                except Exception as e:
                     # For connection errors etc, maybe retry? simplified for now.
                     if attempt < max_retries - 1:
                        wait = 1
                        print(f"DEBUG: Connection Error. Retrying...", flush=True)
                        time.sleep(wait)
                        continue
                     raise e
            
            result = response.json()
            # Extract text
            try:
                ai_response = result['candidates'][0]['content']['parts'][0]['text']
            except (KeyError, IndexError) as e:
                print(f"API Parse Error: {result}")
                ai_response = "I encountered an error processing the response."

            # Update History: We store the 'user_input' (what the user actually said) not the instruction.
            session['history'].append({'role': 'user', 'parts': [real_user_input]})
            session['history'].append({'role': 'model', 'parts': [ai_response]})
            session['state'] = next_state

            return ai_response, next_state

        except Exception as e:
            error_details = str(e)
            if hasattr(e, 'response') and e.response is not None:
                try:
                    error_details += f" | API Response: {e.response.text}"
                except:
                    pass
            print(f"Error calling Gemini REST API: {error_details}")
            return f"I apologize, but I'm having connection trouble. Error: {error_details}", state

