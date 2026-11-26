"""Dedicated screening worker; start ONE worker process per SQLite job database."""
import logging
import os
import time
from catalyst_platform.jobs import claim_next, cleanup_expired, fail_orphaned_running, finish
from catalyst_platform.exploration import execute_condition_exploration

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')


def main():
    if os.getenv('JOB_MODE', 'sync').lower() != 'async':
        raise SystemExit('Set JOB_MODE=async for both web server and worker first.')
    # A process/file lock prevents two workers from racing on startup, where one
    # could incorrectly mark the other's legitimately running jobs as failed.
    from catalyst_platform.worker_lock import exclusive_worker_lock
    with exclusive_worker_lock():
        fail_orphaned_running()
        cleanup_expired()
        logging.info('Screening worker ready (one heavy screening at a time).')
        ticks = 0
        while True:
            task = claim_next()
            if task is None:
                time.sleep(2)
                ticks += 1
                if ticks % 60 == 0:
                    cleanup_expired()
                continue
            job_id, payload = task
            logging.info('Started job %s', job_id)
            try:
                result = execute_condition_exploration(payload)
            except Exception as exc:
                logging.exception('Screening failed for job %s', job_id)
                finish(job_id, error=str(exc))
            else:
                finish(job_id, result=result)
                logging.info('Finished job %s', job_id)


if __name__ == '__main__':
    main()
