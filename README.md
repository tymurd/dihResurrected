# dihResurrected
The most thorough version of the dih discord bot to ever exist

## Run it with Docker
```sh
cp .env.example .env    # then fill in the empty values
mkdir -p data/site && sudo chown -R 1000:1000 data   # the bot runs as user 1000
docker compose up -d
```
Without the second step Docker creates `data/` as root and the bot can't write to it.
