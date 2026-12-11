if __name__ == "__main__":
    from src.main import app

    print("=== FastAPI GenAI Application Structure ===")
    print(f"Title:    {app.title}")
    print(f"Version:  {app.version}")
    paths = app.openapi()["paths"]
    print(f"Routes:   {len(paths)}")
    print("Run: uvicorn src.main:app --reload --port 8000")
    print("Docs: http://localhost:8000/docs")
    print("Endpoints:")
    for path, operations in paths.items():
        print(f"- {','.join(method.upper() for method in operations):9} {path}")
