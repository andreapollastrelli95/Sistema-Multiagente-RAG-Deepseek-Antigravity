# Sistema multi-agente RAG

Istruzioni per l’assistente di programmazione. Rispondi sempre in italiano. Prima di modificare: fai una copia della cartella.
Dopo ogni modifica: prova che l’app si apra e funzioni da PC e da iPhone (versione web). Mai chiavi, password o dati personali nei commit.
Tutto deve restare gratuito: nessuna soluzione che richieda una carta o un piano a pagamento. Non cancellare file o servizi senza chiedere: spostali in `_da_eliminare/`.

## 1. A cosa serve
RAG locale con modelli open (Ollama).
Progetto dimostrativo del portfolio.

## 2. Struttura
- rag_demo.py, documenti/, evaluation/

## 3. Avvio e pubblicazione
```
pip install -r requirements.txt
python rag_demo.py
Pubblicare: git push
```

## 4. Dati e backup
Solo dati di esempio nel repository: il repository stesso è il backup.

## 5. Variabili d’ambiente e chiavi (solo i nomi)
- nessuna

## 6. Cosa NON va toccato
- Niente dati veri: il repository è pubblico

## 7. Problemi più probabili
1. **Quota Gemini esaurita (errore 429)** – Non riguarda questa cartella.
2. **Deploy o avvio fallito** – Push rifiutato: git pull --rebase e poi git push.
3. **PC e iPhone non si sincronizzano** – Questa app non sincronizza: i dati stanno solo sul PC.
4. **Servizio gratuito in sospensione** – Nessun servizio online coinvolto.
5. **Chiave scaduta, revocata o non valida** – Se è un token di pubblicazione (gh, vercel, wrangler): rifai l’accesso con gh auth login / npx vercel login / npx wrangler login.

## 8. Aggiornare il modello Gemini
Questa cartella non usa Gemini: niente da aggiornare.
