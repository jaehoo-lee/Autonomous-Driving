import zipfile, sys, os
A3 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assignment3')
out = sys.argv[1]
files = ['launch.py', 'requirements.txt', 'controller.py', 'rlpkg/segnet.py', 'rlpkg/student.py', 'rlpkg/guard.py', 'rlpkg/__init__.py', 'models/segnet.pt', 'models/student.pt']
open(os.path.join(A3, 'rlpkg', '__init__.py'), 'a').close()
import glob
files += sorted('models/' + os.path.basename(f) for f in glob.glob(os.path.join(A3, 'models', 'student_e*.pt')))
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(os.path.join(A3, f), f)
print(out, [i.filename for i in zipfile.ZipFile(out).infolist()], os.path.getsize(out))
