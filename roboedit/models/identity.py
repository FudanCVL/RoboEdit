"""Judge control: returns the image to edit unchanged. Needs no GPU; useful to check the pipeline end to end."""


class Identity:
    name = "identity"
    max_input_images = None

    def edit(self, prompt, images, current, seed):
        return images[current]
