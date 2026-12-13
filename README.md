# ai-meeting-api-query
Python3 app able to utilize AI for Generrative 12 Step Conversational Summaries, and API queries to produce json output & meeting query results to get query requests of keyword and conversational meeting queries.  *Google updated API calls, correct calls in src-postgresql/ directory.

## Requires
* Linux webserver, Widows Server, also tested on Windows Desktop
* Python3
* Gemini API Key

## QuickStart
1. curl -UseBasicParsing "https://ragpg.matthews.help/health"
2. query with $request = Invoke-RestMethod -Method Post -Uri "https://ragpg.matthews.help/query" ` -ContentType "application/json" ` -Body '{"question": "What meetings are available in Seal Beach?"}'; $request.answer;
3. place in .env file your Gemini API Key
4. pip install -r requirements.txt
5. python service.py install #Installs as Windows Service for JSON responses from python
6. python service.py start #Verify with command python cli.py.
7. python -m uvicorn api:app --host <public IP> --port 8004 // python -m uvicorn api:app --host 0.0.0.0 --port 8004 --ssl-keyfile C:\certs\<domain>-key.pem --ssl-certfile C:\certs\<domain>-chain.pem  *for optional Security https
8. curl.exe 'http://<public IP/domain>:8004/health' shows json output of server app
9. visiting http://<public IP/domain>:8004/docs shows API Endpoints available

![Meeting Query AI Chat Summarizes](successful-service.png)
* Successful Install as Service
![Windows Services on Command Line](api-cmd.png)
* Managing Service through command line

## ToDo:
* Install steps for Postgresql 17 installation on windows, windows firewall concerns, and activating a vector table between database & python3
* Run with NSSM on port 443 without IIS

## Background:
* https://www.longbeachaa.org/matthew-l-naatw-ai-in-aa-new-depth-to-meeting-list-a/

## Examples:
* https://ragpg.matthews.help/ui  AlmaLinux
* https://ragpg.matthews.help/docs  AlmaLinux
* https://ragpg.matthews.help/health  AlmaLinux
* https://win.lovethecode.cloud/finder.html  Windows Server
* https://win.lovethecode.cloud/ui  Windows Server
  
![Meeting Query AI Chat Summarizes](aameetingschat.png)
