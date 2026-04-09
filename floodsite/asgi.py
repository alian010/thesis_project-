import os

from django.core.asgi import get_asgi_application

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "floodsite.settings")

application = get_asgi_application()
