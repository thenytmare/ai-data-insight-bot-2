# main.py
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request, Cookie
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import uuid
import re
from dotenv import load_dotenv
import uvicorn

# Load environment variables from .env file
load_dotenv()

# Import internal services
from file_parser import FileParser
from llm_service import LLMService

# -----------------------------------------------------------------------------
# FastAPI App Configuration
# -----------------------------------------------------------------------------
app = FastAPI(title="AI Data Insight Bot", version="2.0")

# Enable CORS (allow credentials for cookies)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "http://localhost:8000", "http://127.0.0.1:8000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"]
)

# Jinja2 templates for web interface
templates = Jinja2Templates(directory="templates")

# Initialize services
file_parser = FileParser()
llm_service = LLMService()

# -----------------------------------------------------------------------------
# Pydantic Models
# -----------------------------------------------------------------------------
class PhoneNumberRequest(BaseModel):
    phone_number: str

# -----------------------------------------------------------------------------
# Session Handling
# -----------------------------------------------------------------------------
user_sessions: Dict[str, Dict[str, Any]] = {}


def get_session(session_id: Optional[str] = None) -> Dict[str, Any]:
    """Get or create a user session with better validation."""
    print(f"🔑 Getting session for ID: {session_id}")
    
    # Validate session_id exists and is in sessions
    if session_id and session_id in user_sessions:
        session = user_sessions[session_id]
        print(f"📁 Returning existing session with {len(session['files'])} files")
        return session
    
    # Create new session only if no valid session_id
    new_session_id = str(uuid.uuid4())
    user_sessions[new_session_id] = {
        "files": {},
        "phone_number": None,
        "created_at": uuid.uuid4().hex
    }
    print(f"🆕 Created new session: {new_session_id}")
    return user_sessions[new_session_id]

def get_current_files(session_id: Optional[str]) -> Dict[str, Any]:
    """Get current files for a session with better error handling."""
    try:
        session = get_session(session_id)
        files = session.get("files", {})
        print(f"📋 Retrieved {len(files)} files from session {session_id}")
        return files
    except Exception as e:
        print(f"❌ Error getting files from session: {e}")
        return {}

def validate_phone_number(phone: str) -> bool:
    """Validate phone number format."""
    # Remove all non-digit characters except +
    cleaned = re.sub(r'[^\d+]', '', phone)
    # Check if it starts with + and has 10-15 digits, or just has 10-15 digits
    return bool(re.match(r'^(\+\d{10,15}|\d{10,15})$', cleaned))

# -----------------------------------------------------------------------------
# Debugging and Testing Routes
# -----------------------------------------------------------------------------
@app.get("/debug-sessions")
async def debug_sessions():
    """Inspect all active sessions (for debugging)."""
    sessions_info = {
        session_id: {
            "file_count": len(session_data["files"]),
            "files": list(session_data["files"].keys())
        }
        for session_id, session_data in user_sessions.items()
    }
    return {"total_sessions": len(user_sessions), "sessions": sessions_info}

@app.get("/session-verify")
async def verify_session(session_id: Optional[str] = Cookie(default=None)):
    """Verify session storage is working"""
    print(f"🔍 Session verification request - Session ID: {session_id}")
    
    if not session_id or session_id not in user_sessions:
        return {"error": "Session not found", "session_id": session_id}
    
    session = user_sessions[session_id]
    files = session["files"]
    
    print(f"🔍 Session {session_id} has {len(files)} files")
    print(f"🔍 File keys: {list(files.keys())}")
    
    # Check if files are actually stored
    file_details = {}
    for file_id, file_data in files.items():
        file_details[file_id] = {
            "filename": file_data["filename"],
            "has_content": bool(file_data["content"]),
            "content_type": type(file_data["content"]).__name__
        }
    
    return {
        "session_id": session_id,
        "file_count": len(files),
        "file_keys": list(files.keys()),
        "file_details": file_details,
        "all_sessions": list(user_sessions.keys())
    }

@app.get("/test")
async def test_endpoint(session_id: Optional[str] = Cookie(default=None)):
    """Simple health check endpoint."""
    session = get_session(session_id)
    return JSONResponse({
        "message": "✅ API is working!",
        "status": "success",
        "file_count": len(session["files"]),
        "session_id": session_id
    })

# -----------------------------------------------------------------------------
# Frontend Routes
# -----------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """Serve main chat page."""
    return templates.TemplateResponse("chat.html", {"request": request})

@app.get("/chat", response_class=HTMLResponse)
async def chat_interface(request: Request):
    """Serve chat interface page."""
    return templates.TemplateResponse("chat.html", {"request": request})

# -----------------------------------------------------------------------------
# Core API Endpoints
# -----------------------------------------------------------------------------
@app.post("/upload")
async def upload_files(
    files: List[UploadFile] = File(...),
    phone_number: Optional[str] = Form(None),
    session_id: Optional[str] = Cookie(default=None)
):
    """Upload and parse multiple files with session support"""
    print(f"📤 Upload request - Session ID: {session_id}")
    print(f"📤 Files to upload: {[f.filename for f in files]}")
    print(f"📱 Phone number provided: {phone_number}")
    
    # Initialize results outside the try block
    results = []
    session = None
    phone_saved = False
    
    try:
        # FIX: Use existing session or create one
        if session_id and session_id in user_sessions:
            session = user_sessions[session_id]
            print(f"📁 Using existing session: {session_id}")
        else:
            session_id = str(uuid.uuid4())
            session = user_sessions[session_id] = {"files": {}, "phone_number": None, "created_at": uuid.uuid4().hex}
            print(f"🆕 Created new session: {session_id}")
        
        current_files = session["files"]
        print(f"📁 Current files in session before upload: {len(current_files)}")
        
        # Handle phone number if provided
        if phone_number and phone_number.strip():
            phone_number = phone_number.strip()
            if validate_phone_number(phone_number):
                session["phone_number"] = phone_number
                phone_saved = True
                print(f"📱 Phone number saved to session: {phone_number}")
            else:
                print(f"⚠️ Invalid phone number format: {phone_number}")
        
        for file in files:
            try:
                print(f"📄 Processing file: {file.filename}")
                # Parse file content
                content = await file_parser.parse_file(file)
                print(f"✅ File parsed successfully: {file.filename}")
                print(f"📊 Content type: {type(content)}, Keys: {content.keys() if isinstance(content, dict) else 'Not dict'}")
                
                # Store in session with a unique ID
                file_id = f"{file.filename}_{uuid.uuid4().hex[:8]}"
                current_files[file_id] = {
                    "filename": file.filename,
                    "content": content,
                    "file_type": file.content_type
                }
                
                results.append({
                    "file_id": file_id,
                    "filename": file.filename,
                    "status": "success",
                    "content_preview": str(content)[:200] + "..." if len(str(content)) > 200 else str(content)
                })
                
                print(f"💾 Stored file in session: {file_id}")
                
            except Exception as e:
                print(f"❌ Error processing {file.filename}: {e}")
                import traceback
                traceback.print_exc()
                results.append({
                    "filename": file.filename,
                    "status": "error", 
                    "error": str(e)
                })
        
        print(f"✅ Upload completed. Total files in session: {len(current_files)}")
        print(f"📁 Files in session now: {list(current_files.keys())}")
        
        # Verify session storage
        print(f"🔍 Session verification - user_sessions[{session_id}]: {len(user_sessions[session_id]['files'])} files")
        
        # Create response with session cookie
        response = JSONResponse(content={
            "files": results,
            "session_files_count": len(current_files),
            "session_id": session_id,
            "phone_saved": phone_saved
        })
        response.set_cookie(
            key="session_id",
            value=session_id,
            httponly=True,
            max_age=3600,
            samesite="lax"
        )
        print(f"🍪 Session cookie set: {session_id}")
        
        return response
        
    except Exception as e:
        print(f"💥 CRITICAL UPLOAD ERROR: {e}")
        import traceback
        traceback.print_exc()
        
        # Make sure we return a valid response even on error
        if not results:  # If no results were created, create an error result
            results = [{
                "filename": "unknown",
                "status": "error", 
                "error": f"Upload failed: {str(e)}"
            }]
            
        return JSONResponse(
            status_code=500,
            content={"files": results, "error": f"Internal server error: {str(e)}"}
        )

@app.post("/chat")
async def chat_query(
    question: str = Form(...),
    session_id: Optional[str] = Cookie(default=None)
):
    """Ask a question based on uploaded files' content."""
    print(f"💬 Chat request — Session ID: {session_id}")
    
    # Enhanced session debugging
    print(f"🔍 All active sessions: {list(user_sessions.keys())}")
    
    current_files = get_current_files(session_id)

    print(f"❓ Question: {question}")
    print(f"📊 Files in session: {len(current_files)}")
    print(f"📁 File IDs: {list(current_files.keys())}")

    if not current_files:
        # More detailed error
        raise HTTPException(
            status_code=400, 
            detail=f"No files found in session. Session ID: {session_id}. Available sessions: {list(user_sessions.keys())}"
        )

    try:
        # Prepare combined context - but be mindful of size
        context = "UPLOADED FILES:\n"
        for file_id, file_data in current_files.items():
            context += f"\n--- FILE: {file_data['filename']} ---\n"
            context += f"TYPE: {file_data.get('file_type', 'Unknown')}\n"
            
            # For large files, create a summary instead of full content
            file_content = file_data['content']
            if isinstance(file_content, dict) and 'data_preview' in file_content:
                # Use structured summary for large datasets
                context += f"COLUMNS: {file_content.get('columns', [])}\n"
                context += f"SHAPE: {file_content.get('shape', 'Unknown')}\n"
                context += f"KEY_AGGREGATIONS: {file_content.get('key_aggregations', {})}\n"
                context += f"TOP_LISTS: {file_content.get('top_lists', {})}\n"
            else:
                # For text files, use limited content
                content_str = str(file_content)
                if len(content_str) > 2000:
                    context += f"CONTENT: {content_str[:2000]}... [truncated]\n"
                else:
                    context += f"CONTENT: {content_str}\n"

        print(f"📝 Context prepared with {len(current_files)} files")
        print(f"📏 Context length: {len(context)} characters")

        # Query the LLM with session data for tool access
        session = get_session(session_id)
        response = await llm_service.query_files(question, context, session)
        print(f"🤖 LLM response generated successfully")

        return {
            "question": question,
            "response": response,
            "files_used": list(current_files.keys()),
            "session_id": session_id
        }

    except Exception as e:
        print(f"❌ Chat error: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")

@app.post("/chat-debug")
async def chat_debug(
    question: str = Form(...),
    session_id: Optional[str] = Cookie(default=None)
):
    """Debug endpoint to identify session issues"""
    print(f"🔧 DEBUG - Session ID from cookie: {session_id}")
    print(f"🔧 DEBUG - All sessions: {list(user_sessions.keys())}")
    
    # Check if we have any sessions with files
    sessions_with_files = [sid for sid, data in user_sessions.items() if data["files"]]
    print(f"🔧 DEBUG - Sessions with files: {sessions_with_files}")
    
    # If session doesn't match, try to find the right one
    current_files = {}
    used_session_id = session_id
    
    if session_id and session_id in user_sessions:
        current_files = user_sessions[session_id]["files"]
        print(f"🔧 DEBUG - Found {len(current_files)} files in session {session_id}")
    else:
        print(f"🔧 DEBUG - Session {session_id} not found or invalid")
        # Try to use any session with files
        for sid in sessions_with_files:
            if user_sessions[sid]["files"]:
                used_session_id = sid
                current_files = user_sessions[sid]["files"]
                print(f"🔧 DEBUG - Using session with files: {used_session_id}")
                break
    
    if not current_files:
        return JSONResponse(
            status_code=400,
            content={
                "error": "No files found in any session",
                "session_from_cookie": session_id,
                "used_session": used_session_id,
                "available_sessions": list(user_sessions.keys()),
                "sessions_with_files": sessions_with_files
            }
        )
    
    # Process the question normally
    context = "UPLOADED FILES:\n"
    for file_id, file_data in current_files.items():
        context += f"\n--- FILE: {file_data['filename']} ---\n"
        context += f"TYPE: {file_data.get('file_type', 'Unknown')}\n"
        file_content = file_data['content']
        if isinstance(file_content, dict) and 'columns' in file_content:
            context += f"COLUMNS: {file_content.get('columns', [])}\n"
            context += f"SHAPE: {file_content.get('shape', 'Unknown')}\n"
            context += f"KEY_AGGREGATIONS: {file_content.get('key_aggregations', {})}\n"
        else:
            content_str = str(file_content)
            context += f"CONTENT: {content_str[:1000]}...\n" if len(content_str) > 1000 else f"CONTENT: {content_str}\n"

    print(f"🔧 DEBUG - Context length: {len(context)}")
    session = get_session(used_session_id)
    response = await llm_service.query_files(question, context, session)
    
    return {
        "question": question,
        "response": response,
        "session_from_cookie": session_id,
        "session_used": used_session_id,
        "files_used": list(current_files.keys()),
        "debug_info": {
            "available_sessions": list(user_sessions.keys()),
            "sessions_with_files": sessions_with_files
        }
    }

@app.post("/save-phone")
async def save_phone_number(
    request: PhoneNumberRequest,
    session_id: Optional[str] = Cookie(default=None)
):
    """Save phone number to the current session."""
    print(f"📱 Save phone request — Session ID: {session_id}")
    print(f"📱 Phone number: {request.phone_number}")
    
    # Validate phone number
    if not validate_phone_number(request.phone_number):
        raise HTTPException(
            status_code=400,
            detail="Invalid phone number format. Please enter a valid phone number."
        )
    
    # Get or create session
    session = get_session(session_id)
    session["phone_number"] = request.phone_number
    
    print(f"✅ Phone number saved to session: {session_id}")
    
    return {
        "message": "Phone number saved successfully",
        "phone_number": request.phone_number,
        "session_id": session_id
    }

@app.get("/files")
async def get_current_files_endpoint(session_id: Optional[str] = Cookie(default=None)):
    """Return list of uploaded files for the active session."""
    print(f"📋 Fetching file list — Session ID: {session_id}")

    current_files = get_current_files(session_id)
    files_list = [
        {"file_id": fid, "filename": data["filename"], "file_type": data["file_type"]}
        for fid, data in current_files.items()
    ]

    print(f"📁 Returning {len(files_list)} files")
    return {"files": files_list, "session_id": session_id}

@app.get("/phone")
async def get_phone_number(session_id: Optional[str] = Cookie(default=None)):
    """Get the phone number for the current session."""
    session = get_session(session_id)
    phone_number = session.get("phone_number")
    return {
        "phone_number": phone_number,
        "has_phone": phone_number is not None,
        "session_id": session_id
    }

@app.delete("/files/clear")
async def clear_files(session_id: Optional[str] = Cookie(default=None)):
    """Clear all uploaded files for current session."""
    session = get_session(session_id)
    count = len(session["files"])
    session["files"].clear()
    print(f"🗑️ Cleared {count} files for session {session_id}")
    return {"message": f"Cleared {count} files", "session_id": session_id}


# -----------------------------------------------------------------------------
# Run App
# -----------------------------------------------------------------------------
# if __name__ == "__main__":
#     uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)