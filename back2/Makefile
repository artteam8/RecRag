.PHONY:
	rebuild
	down
	up
	reup
	logs
	start

SHELL = bash

rebuild:
	@docker compose down
	@docker compose up -d --build

down:
	@docker compose down

up:
	@docker compose up -d

reup:
	@docker compose restart

logs:
	@docker compose logs ${Service}

start:
	@source venv/bin/activate && \
	set -a && \
	source .env && \
	set +a && \
	gunicorn --chdir lexcrm config.wsgi --bind 127.0.0.1:8000 --access-logfile - --error-logfile - --log-level info --capture-output --preload
