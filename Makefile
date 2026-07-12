.PHONY: demo test clean

demo:
	python3 dashboard.py

test:
	cd tests && python3 run.py

clean:
	rm -rf reports __pycache__ tests/__pycache__ *.pyc
