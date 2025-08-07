# Essay Assistant

A specialized AI assistant application that responds to all queries in structured essay format, built using the AI DIAL SDK.

## Overview

This application wraps GPT-4o to create an essay-focused assistant that transforms any user input into a well-structured academic essay format. Whether you ask a simple question or request complex analysis, the assistant will always respond with a formal essay structure.

## Branches
- in the `main` branch you can find simple version of Essay Assistant
- in the `with-deployment-tools` branch you can find version with Essay Assistant with Deployment tools and streaming tool execution results into the Stage

## Requirements

- Python 3.11+
- AI DIAL environment or compatible API endpoint
- Required dependencies listed in `requirements.txt`

## Installation

1. Clone this repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Configuration

Set the following environment variables:

- `DIAL_URL`: AI DIAL API endpoint (defaults to `http://localhost:8080`)
- `PORT`: Application port (defaults to `5035`)

## Usage

### Running the Application

```bash
python -m app.py
```

The application will start on the configured port and expose the essay assistant as a chat completion endpoint.

### API Endpoint

- **Deployment Name**: `essay-assistant`
- **Method**: POST
- **Endpoint**: `/chat/completions`
