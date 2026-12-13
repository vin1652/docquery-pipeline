
from database import Base, engine
from models import Document, Job

Base.metadata.create_all(bind=engine)

print("Database tables created or already exist.")
