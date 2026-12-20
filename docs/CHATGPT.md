# Optional ChatGPT setup

Cloud descriptions happen only when you press **Space**. All AI settings and
credentials belong in **`.local/`**, which is excluded from Git and the source
archive. The public settings file contains no AI credentials.

```sh
python3 -m venv .venv
.venv/bin/python3 -m pip install -r requirements/cloud.txt
mkdir -p .local
chmod 700 .local
cp config/openai.example.conf .local/openai.conf
chmod 600 .local/openai.conf
```

If your local settings already exist, keep them instead of copying the example.

The default mode uses browser sign-in with your ChatGPT account. Press **L**, or:

```sh
.venv/bin/python3 python/chatgpt_auth.py login
```

For API mode, set `ai_auth_mode=api_key` in `.local/openai.conf` and supply
`OPENAI_API_KEY`, or place your key in `.local/openai_api_key` with private file
permissions. API billing is separate from a ChatGPT subscription. The model
setting also belongs in `.local/openai.conf`.
