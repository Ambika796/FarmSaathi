# 🌱 FarmSaathi
### AI-Driven Smart Farming Assistant with Multilingual Agricultural Guidance and Farmer Support

FarmSaathi is a smart farming assistance platform designed to help farmers access agricultural guidance through a simple, multilingual conversational interface. It provides guidance on crop health, irrigation, soil health, and fertilizer-related queries.

The project combines a **Next.js frontend** with a **Python FastAPI backend** to deliver an accessible and responsive farming support experience.

## 🚀 Live Demo

- **Frontend:** https://farm-saathi-three.vercel.app/
- **Backend:** https://farmsaathi-backend-406i.onrender.com
- **GitHub:** https://github.com/Ambika796/FarmSaathi

> **Demo note:** The current deployed backend is configured to use mock AI mode. AI integrations are present in the project code, but the live demo should not be considered a production deployment of live AI services.

## ✨ Key Features

- **Multilingual Interface:** Language options include English, Marathi, and Hindi.
- **Agricultural Guidance:** Supports queries related to irrigation, crop health, soil health, and fertilizers.
- **Conversational Interaction:** Maintains relevant session context such as crop, soil type, and crop age.
- **Responsive Interface:** Designed to work across desktop and mobile devices.
- **Progressive Web App:** Includes PWA support for an app-like experience.
- **Backend Communication:** Uses FastAPI endpoints and WebSocket communication.
- **Semantic Matching:** Uses sentence-transformers-based semantic matching for relevant agricultural guidance.
- **Extensible Architecture:** Provides a foundation for integrating additional AI-powered agricultural services.

## 🛠️ Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | Next.js, React, TypeScript |
| Styling | Tailwind CSS |
| Backend | Python, FastAPI |
| Server | Uvicorn |
| AI / NLP | Sentence Transformers |
| Communication | REST API, WebSocket |
| Deployment | Vercel, Render |
| Development | Git, GitHub |

## 🏗️ Architecture

```text
             Farmer / User
                   |
                   v
          Next.js Frontend
          (Vercel Deployment)
                   |
                   v
           FastAPI Backend
          (Render Deployment)
                   |
          -------------------
          |        |        |
          v        v        v
       Irrigation Crop    Soil &
        Guidance  Health  Fertilizer
          |        |        |
          -------------------
                   |
                   v
       Agricultural Knowledge
          & NLP Components
                   |
                   v
             User Response
```

## 📂 Project Structure

```text
FarmSaathi/
│
├── backend/
│   ├── main.py
│   ├── requirements.txt
│   └── ...
│
├── frontend/
│   ├── app/
│   ├── public/
│   ├── package.json
│   └── ...
│
├── .github/
│   └── workflows/
│
├── Dockerfile
├── render.yaml
└── README.md
```

*The tree is a simplified overview; refer to the repository for the complete file structure.*

## ⚙️ Run Locally

### Prerequisites

- Python 3.11
- Node.js and npm
- Git

### 1. Clone the repository

```bash
git clone https://github.com/Ambika796/FarmSaathi.git
cd FarmSaathi
```

### 2. Set up the backend

```bash
cd backend

py -3.11 -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt
```

Start the FastAPI server:

```bash
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Backend will be available at:

`http://127.0.0.1:8000`

### 3. Set up the frontend

Open another terminal:

```bash
cd frontend

npm install
```

Configure the frontend environment variable using the provided `.env.example` file. For local development, the backend URL should point to:

```env
NEXT_PUBLIC_BACKEND_URL=http://127.0.0.1:8000
```

Start the frontend:

```bash
npm run dev
```

Frontend will be available at:

`http://localhost:3000`

## 🔮 Future Enhancements

- Expand multilingual agricultural support.
- Improve access to verified agricultural information.
- Enable production-ready AI-powered responses.
- Enhance voice-based farmer interaction.
- Expand agricultural knowledge resources.
- Improve testing, reliability, and scalability.

## 🎓 Internship

Developed as part of the **Infosys Springboard Virtual Internship 7.0**.

## 👩‍💻 Author

**Ambika Ravindrakumar Sidgiddi**

- GitHub: [Ambika796](https://github.com/Ambika796)
- LinkedIn: [Ambika Sidgiddi](https://linkedin.com/in/ambika-sidgiddi-124163302)

---

⭐ If you find this project interesting, consider giving the repository a star!
