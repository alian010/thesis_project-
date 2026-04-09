import os

from django.core.wsgi import get_wsgi_application

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "floodsite.settings")

application = get_wsgi_application()
