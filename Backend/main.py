# main.py
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request, Cookie
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.templating import Jinja2Templates
from typing import List, Dict, Any, Optional
import uuid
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
    allow_origins=["http://localhost:8000", "http://127.0.0.1:8000", "*"],  # adjust for your frontend
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Jinja2 templates for web interface
templates = Jinja2Templates(directory="templates")

# Initialize services
file_parser = FileParser()
llm_service = LLMService()

# -----------------------------------------------------------------------------
# Session Handling
# -----------------------------------------------------------------------------
user_sessions: Dict[str, Dict[str, Any]] = {}


def get_session(session_id: Optional[str] = None) -> Dict[str, Any]:
    """Get or create a user session."""
    print(f"🔑 Getting session for ID: {session_id}")
    
    # FIX: Check if session_id is valid before creating new session
    if session_id and session_id in user_sessions:
        session = user_sessions[session_id]
        print(f"📁 Returning existing session with {len(session['files'])} files")
        return session
    
    # Only create new session if no valid session_id provided
    new_session_id = str(uuid.uuid4())
    user_sessions[new_session_id] = {
        "files": {},
        "created_at": uuid.uuid4().hex
    }
    print(f"🆕 Created new session: {new_session_id}")
    return user_sessions[new_session_id]


def get_current_files(session_id: Optional[str]) -> Dict[str, Any]:
    """Get current files for a session."""
    session = get_session(session_id)
    return session["files"]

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
    session_id: Optional[str] = Cookie(default=None)
):
    """Upload and parse multiple files with session support"""
    print(f"📤 Upload request - Session ID: {session_id}")
    
    # Initialize results outside the try block
    results = []
    
    try:
        # FIX: Use existing session or create one
        if session_id and session_id in user_sessions:
            session = user_sessions[session_id]
            print(f"📁 Using existing session: {session_id}")
        else:
            session_id = str(uuid.uuid4())
            session = user_sessions[session_id] = {"files": {}, "created_at": uuid.uuid4().hex}
            print(f"🆕 Created new session: {session_id}")
        
        current_files = session["files"]
        
        for file in files:
            try:
                print(f"📄 Processing file: {file.filename}")
                # Parse file content
                content = await file_parser.parse_file(file)
                print(f"✅ File parsed successfully: {file.filename}")
                
                # Store in session with a unique ID
                file_id = f"{file.filename}_{len(current_files)}"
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
                
            except Exception as e:
                print(f"❌ Error processing {file.filename}: {e}")
                results.append({
                    "filename": file.filename,
                    "status": "error", 
                    "error": str(e)
                })
        
        print(f"✅ Upload completed. Total files in session: {len(current_files)}")
        
        # Create response with session cookie
        response = JSONResponse(content={"files": results})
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
    current_files = get_current_files(session_id)

    print(f"💬 Chat request — Session ID: {session_id}")
    print(f"❓ Question: {question}")
    print(f"📊 Files in session: {len(current_files)}")

    if not current_files:
        raise HTTPException(status_code=400, detail="No files uploaded yet. Please upload files first.")

    try:
        # Prepare combined context
        context = "UPLOADED FILES:\n"
        for file_id, file_data in current_files.items():
            context += f"\n--- FILE: {file_data['filename']} ---\n"
            context += f"TYPE: {file_data.get('file_type', 'Unknown')}\n"
            context += f"CONTENT: {file_data['content']}\n"

        print(f"📝 Context ready with {len(current_files)} files")

        # Query the LLM
        response = await llm_service.query_files(question, context)
        print(f"🤖 LLM response generated successfully")

        return {
            "question": question,
            "response": response,
            "files_used": list(current_files.keys()),
            "session_id": session_id
        }

    except Exception as e:
        print(f"❌ Chat error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")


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
