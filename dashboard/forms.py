from django import forms


class FloodUploadForm(forms.Form):
    image = forms.FileField(
        label="Flood TIFF Image",
        help_text="Upload one .tif or .tiff image for flood yes/no prediction.",
        widget=forms.ClearableFileInput(attrs={"accept": ".tif,.tiff"}),
    )
    threshold = forms.FloatField(
        label="Flood Threshold",
        min_value=0.0,
        max_value=1.0,
        initial=0.5,
        required=False,
    )


class HomeRoadUploadForm(forms.Form):
    image = forms.ImageField(
        label="Home-Road RGB Image",
        help_text="Upload one .jpg, .jpeg, or .png image for home and road analysis.",
        widget=forms.ClearableFileInput(attrs={"accept": ".jpg,.jpeg,.png"}),
    )

