from django.urls import path

from . import views

urlpatterns = [
    path("", views.index, name="index"),
    path("api/upload/", views.upload, name="upload"),
    path("api/ask/", views.ask, name="ask"),
    path("api/documents/<int:doc_id>/", views.delete_document, name="delete_document"),
    path("health/", views.health, name="health"),
]
