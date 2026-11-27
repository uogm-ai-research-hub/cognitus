# A detection that is not an object of the scene graph: a place ("kitchen"), the floor or a wall (measured by the
# structure layer instead), a material, an abstract tag, an image term or a body part.

string label
string category      # place | place_generic | structure | material | abstract | image | part
float32 confidence
float32 coverage     # share of the image it covers
