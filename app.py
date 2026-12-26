import streamlit as st
from search import sample, load_model, encode_images, build_index, search, Image, ImageOps, io
st.set_page_config(page_title='Frame Finder', layout='wide')
st.caption('IMAGE RETRIEVAL   /   CLIP + FAISS')
st.title('Frame Finder')
st.write('Search a collection by subject, then compare what changes when you exclude something.')

@st.cache_resource
def encoder():
    return load_model()

@st.cache_resource
def demo():
    photos, _, names = sample()
    return photos, names, build_index(encode_images(*encoder(), photos))

uploads = st.sidebar.file_uploader('Use your own collection (up to 100 photos)',type=['jpg','jpeg','png'],accept_multiple_files=True)
if uploads:
    if len(uploads)>100:
        st.error('Choose at most 100 photos.')
        st.stop()
    key = [(f.file_id,f.name) for f in uploads]
    if st.session_state.get('key') != key:
        photos, names = [], []
        for f in uploads:
            try:
                im = Image.open(io.BytesIO(f.getvalue()))
                im.thumbnail((1024,1024))
                photos.append(ImageOps.exif_transpose(im).convert('RGB'))
                names.append(f.name)
            except (OSError, Image.DecompressionBombError):
                st.warning('Skipped an unreadable or oversized image.')
        if not photos:
            st.stop()
        st.session_state.collection = photos,names,build_index(encode_images(*encoder(),photos))
        st.session_state.key = key
    photos,names,index = st.session_state.collection
else:
    with st.spinner('Preparing the sample gallery. The first run downloads CLIP and COCO128.'):
        photos,names,index = demo()
st.sidebar.write(f'{len(photos)} photos indexed')
weight = st.sidebar.slider('Exclusion weight',0.,1.,0.5,0.05)
st.sidebar.caption('Higher weights can push relevant images down too. A low similarity score cannot prove absence.')
a,b = st.columns(2)
topic = a.text_input('Find','a dog')
avoid = b.text_input('Exclude','people')
if topic.strip():
    for method, ids in search(*encoder(),index,topic,avoid,weight).items():
        st.subheader(method)
        for c,i in zip(st.columns(len(ids)),ids):
            c.image(photos[i],caption=names[i],width='stretch')
st.caption('Default collection • COCO128 via Ultralytics   |   Independent prototype inspired by IIT Delhi COL764, project 13')
